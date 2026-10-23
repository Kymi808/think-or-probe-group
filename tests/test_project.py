import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from think_or_probe.backbone import CausalTransformer
from think_or_probe.contracts import BackboneConfig
from think_or_probe.fast import FastModel
from think_or_probe.slow import SlowResidual
from think_or_probe.components import UpdatedResponse
from think_or_probe.memory_features import aggregate
from think_or_probe.training import load_training, fit_router, save_new
from think_or_probe.runtime import load_router, router_features
from think_or_probe.state import event_arrays
from think_or_probe.state_ops import update
from think_or_probe.types import UserEpisodeState, HistoryEvent, Source, Split
from think_or_probe.settings import bundle_path, load_array
from think_or_probe.candidates import AdmissibleInputs, rule_scores, top_source
from think_or_probe.router_features import RouterFeatures
from think_or_probe.types import Feature, Origin


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_observed_feedback_updates_history(self):
        state = UserEpisodeState(1, (HistoryEvent(2, .5, Source.BIG_MATRIX),), (), 0, Split.VALIDATION, 'example')
        next_state = update(state, 3, .75)
        self.assertEqual(state.request_step, 0)
        arrays = event_arrays(next_state)
        self.assertEqual(arrays['item_ids'][0, :2].tolist(), [3, 4])
        self.assertEqual(arrays['observed_utilities'][0, 1], .75)
        with self.assertRaises(ValueError):
            update(next_state, 3, .2)

    def test_encoder_rejects_empty_history(self):
        model = CausalTransformer(BackboneConfig(10, 2), torch.zeros((11, 1), dtype=torch.long)).eval()
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 5), dtype=torch.long), torch.zeros((1, 5)), torch.zeros((1, 5), dtype=torch.bool))

    def test_fast_and_slow_are_finite(self):
        x = torch.randn(1, 4, 214)
        fast = FastModel(214, 'dcn')
        slow = SlowResidual('dcat').eval()
        history = torch.randn(1, 5, 64)
        mask = torch.ones((1, 5), dtype=torch.bool)
        self.assertEqual(fast(x).shape, (1, 4))
        self.assertTrue(torch.equal(slow(x, history, mask, ('request',)), torch.zeros((1, 4))))

    def test_slow_cache_rejects_new_weights(self):
        model = SlowResidual('dcat').eval()
        cache = model.cache_history(torch.randn(1, 3, 64), torch.ones((1, 3), dtype=torch.bool), ('a',))
        with torch.no_grad():
            model.output.bias.add_(1)
        with self.assertRaises(ValueError):
            model.score_cached(torch.randn(1, 2, 214), cache, ('a',))

    def test_response_distribution(self):
        model = UpdatedResponse()
        p = model.distribution(np.zeros((4, 214), np.float32), 0)
        np.testing.assert_allclose(p.sum(1), 1, rtol=1e-6)
        self.assertEqual(p.shape, (4, 5))

    def test_memory_rejects_same_user(self):
        neighbors = {'kind': 'hnsw_cross_user', 'entry_ids': [1], 'source_users': [4],
                     'next_items': [2], 'rewards': [.5], 'similarities': [.8]}
        with self.assertRaises(ValueError):
            aggregate(np.asarray([2]), neighbors, 4)

    def test_training_scope(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'rows.npz'
            np.savez(p, partition='validation', users=np.asarray([1]), features=np.zeros((1, 8)))
            with self.assertRaises(ValueError):
                load_training(p, {1})
            np.savez(p, partition='meta_train', users=np.asarray([2]), features=np.zeros((1, 8)))
            with self.assertRaises(ValueError):
                load_training(p, {1})

    def test_router_checkpoint_round_trip(self):
        names = ['fast_entropy', 'fast_top_score_margin']
        x = np.asarray([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        data = {'partition': np.asarray('meta_train'), 'features': x,
                'users': np.asarray([1, 1, 2, 2]), 'returns': np.tile([1., 2., .5, 1.5], (4, 1))}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'router.pt'
            fit_router(data, {'id': 'linear_gain', 'kind': 'ridge', 'alpha': 1., 'target': 'gain_relative_F'}, names, 'FSME', 566, path)
            first = load_router(path)
            second = load_router(path)
            features = [router_features(dict(zip(names, row)), 0) for row in x]
            np.testing.assert_array_equal(first.predict(features), second.predict(features))
            choices, _ = first.decide(features, np.zeros((4, 4)), np.zeros((4, 4)), (0., 0.), np.ones((4, 4), bool))
            self.assertEqual(choices, ['S'] * 4)
            with self.assertRaises(FileExistsError):
                save_new(path, {})

    def test_bundle_path_cannot_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                bundle_path(folder, '../secret')

    def test_mapped_candidate_inputs_preserve_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            raw = {'vectors': np.ones((4, 64), np.float32), 'counts': np.arange(4),
                   'transitions': np.arange(16).reshape(4, 4), 'categories': np.ones((4, 2))}
            for name, value in raw.items():
                np.save(p / f'{name}.npy', value)
            mapped = {name: load_array(p / f'{name}.npy') for name in raw}
            def inputs(values):
                return AdmissibleInputs(np.ones(64, np.float32), values['vectors'],
                    values['counts'], values['transitions'], values['categories'],
                    np.asarray([0]), np.asarray([.5], np.float32), frozenset({1, 2, 3}))
            expected = rule_scores(inputs(raw))
            for name, scores in rule_scores(inputs(mapped)).items():
                np.testing.assert_array_equal(scores, expected[name])
                actual_ids, actual_scores = top_source(scores)
                wanted_ids, wanted_scores = top_source(expected[name])
                np.testing.assert_array_equal(actual_ids, wanted_ids)
                np.testing.assert_array_equal(actual_scores, wanted_scores)

    def test_router_rejects_privileged_and_future_features(self):
        for feature in (Feature(.5, Origin.HIDDEN_RESPONSE),
                        Feature(.5, Origin.REVEALED_HISTORY, observed_step=1),
                        Feature(.5, Origin.FAST, fitted_on=frozenset({Split.VALIDATION}))):
            with self.assertRaises(ValueError):
                RouterFeatures({'fast_entropy': feature}, 1)


if __name__ == '__main__':
    unittest.main()
