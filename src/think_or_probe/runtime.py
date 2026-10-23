"""Load trained components and serve from observed user history."""
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .backbone import CausalTransformer
from .sasrec import ResponseAwareSASRec
from .contracts import BackboneConfig
from .pooling import LearnedInterestPooling
from .fast import FastModel
from .slow import SlowResidual
from .memory_model import ResidualHead
from .memory_features import aggregate
from .components import UpdatedSlow, UpdatedResponse, ContinuationModel
from .response import ResponseModel
from .candidates import AdmissibleInputs, rule_scores, top_source, union_candidates, build_features
from .state import event_arrays, DecisionView
from .state_ops import served_items, update, cheap
from .types import UserEpisodeState, HistoryEvent, Source, Split, Feature, Origin
from .router_features import RouterFeatures
from .router import Router, Tree
from .costs import CostEstimator
from .explore import choose
from .adapted_explore import updated_probe
from .retrieval import Retrieval
from .settings import SOURCES, read_json, bundle_path, load_array
from .validation import require


def load_weights(model, path):
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return model.requires_grad_(False).eval()


def load_router(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    recipe, saved = data['recipe'], data['payload']
    if recipe['kind'] == 'ridge':
        payload = saved['coefficients'].numpy()
    elif recipe['kind'] == 'tree':
        payload = Tree(recipe['depth'], recipe['minimum_leaf_users'])
        payload.nodes = saved['nodes']
    else:
        payload = nn.Sequential(nn.Linear(len(data['names']), 32), nn.ReLU(),
                                nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, len(data['actions'])))
        payload.load_state_dict(saved['state_dict'])
    return Router(data['names'], data['actions'], recipe, data['center'].numpy(), data['scale'].numpy(), payload)


def router_features(values, step):
    origins = {name: Origin.FAST if name in ('fast_entropy', 'fast_top_score_margin') else
               Origin.STATE if name in ('history_length', 'history_support', 'interest_disagreement') else
               Origin.RETRIEVAL for name in values}
    return RouterFeatures({name: Feature(float(value), origins[name]) for name, value in values.items()}, step)


class Engine:
    def __init__(self, root, seed=566, device='cpu'):
        self.root, self.seed, self.device = Path(root), seed, torch.device(device)
        self.manifest = read_json(self.root / 'manifest.json')
        require(seed in self.manifest['seeds'], 'Requested seed is not included in this bundle')
        self.config = read_json(self.root / 'config.json')
        self.users = read_json(self.root / 'users.json')
        self.availability = read_json(self.root / 'availability.json')
        self.retrieval = None
        folder = self.root / f'models/{seed}'
        payload = torch.load(folder / 'encoder.pt', map_location='cpu', weights_only=True)
        cls = ResponseAwareSASRec if payload['architecture'] == 'sasrec' else CausalTransformer
        self.encoder = cls(BackboneConfig(**payload['config']), payload['state_dict']['tokens.item_categories'])
        self.encoder.load_state_dict(payload['state_dict'], strict=True)
        self.encoder.requires_grad_(False).eval().to(self.device)
        self.pooling = LearnedInterestPooling(64, payload['interests'])
        self.pooling.load_state_dict(payload['pooling'], strict=True)
        self.pooling.requires_grad_(False).eval().to(self.device)
        self.fast = load_weights(FastModel(214, 'dcn'), folder / 'fast.pt')
        self.vectors = load_array(self.root / f'item_vectors/{seed}.npy')
        self.counts = load_array(self.root / 'counts.npy')
        self.transitions = load_array(self.root / 'transitions.npy')
        self.categories = load_array(self.root / 'categories.npy')
        self.retrieval = Retrieval(self.root, seed)

    def initial(self, user):
        require(str(user) in self.users, 'Final-test and unknown users are unavailable')
        row = self.users[str(user)]
        events = tuple(HistoryEvent(int(i), float(r), Source.BIG_MATRIX, time_gap=float(g))
                       for i, r, g in row['history'])
        return UserEpisodeState(user, events, (), 0, Split(row['partition']), f'user-{user}')

    def build(self, state):
        start = time.perf_counter()
        require(str(state.user_id) in self.users, 'User outside the bundle')
        require(state.split.value == self.users[str(state.user_id)]['partition'], 'User split changed')
        before = state.fingerprint
        inputs = {k: torch.from_numpy(v).to(self.device) for k, v in event_arrays(state).items()}
        with torch.no_grad():
            encoded = self.encoder(**inputs)
            q = self.pooling(encoded.hidden_states, encoded.valid_mask)[0, 0].cpu().numpy()
        served = served_items(state)
        available = frozenset(self.availability[str(state.user_id)]) - served
        events = (state.base_history + state.revealed_events)[-100:]
        data = AdmissibleInputs(q, self.vectors, self.counts, self.transitions, self.categories,
                               np.asarray([e.item_id for e in events], np.int64),
                               np.asarray([e.observed_reward for e in events], np.float32), available, served)
        scores = rule_scores(data)
        dense = np.asarray(self.retrieval.request('dense', q)['ids'], dtype=np.int64)
        sources = {'dense': (dense, np.sum(self.vectors[dense] * q, axis=1))}
        sources.update({s: top_source(scores[s]) for s in SOURCES[1:]})
        candidates = union_candidates(sources, available, served)
        require(len(candidates.ids) > 0, 'No eligible candidates remain')
        x = build_features(data, candidates, scores, self.config['features'])
        with torch.no_grad():
            logits = self.fast(torch.from_numpy(x)).numpy()
        predictions = 1 / (1 + np.exp(-logits))
        require(state.fingerprint == before and all(np.isfinite(v).all() for v in (q, x, logits, predictions)),
                'State mutation or nonfinite output')
        return DecisionView(state, candidates.ids, x, logits, predictions, q, encoded.hidden_states,
                            encoded.valid_mask, available, candidates.fingerprint,
                            (time.perf_counter() - start) * 1000)

    def close(self):
        if self.retrieval is not None:
            self.retrieval.close()


class Recommender:
    def __init__(self, root, seed=566, system='original', arm='fast_occupancy', horizon=5,
                 router_seed=566, actions='FSME', device='cpu'):
        self.engine = Engine(root, seed, device)
        self.seed, self.system = seed, system
        folder = Path(root) / f'models/{seed}'
        try:
            self.slow = load_weights(SlowResidual('dcat'), folder / 'slow.pt')
            self.memory = load_weights(ResidualHead('m_rescore'), folder / 'memory.pt')
            self.response = load_weights(ResponseModel(), folder / 'response.pt')
            self.updated_slow = load_weights(UpdatedSlow(), folder / arm / 'slow.pt')
            self.updated_response = load_weights(UpdatedResponse(), folder / arm / 'response.pt')
            self.continuation = load_weights(ContinuationModel(), folder / arm / 'continuation.pt')
            entries = read_json(Path(root) / 'routers.json')
            entry = next(e for e in entries if (e['system'], e['arm'], e['component_seed'], e['router_seed'], e['horizon'], ''.join(e['actions'])) ==
                         (system, arm, seed, router_seed, horizon, actions))
            self.router = load_router(bundle_path(root, entry['checkpoint']))
            self.cost = CostEstimator.from_record(entry['cost_model'])
        except BaseException:
            self.engine.close()
            raise

    def select(self, action, view):
        require(action in ('F', 'S', 'M', 'E'), 'Unknown action')
        start = time.perf_counter()
        if action == 'F':
            return int(view.ids[view.top]), {'probe_interactions': 0}
        if action == 'E':
            if self.system in ('adapt_E_only', 'adapt_S_and_E'):
                return updated_probe(view, self.engine, self.updated_response, self.continuation,
                                     'combined', 'evoi', self.seed)
            return choose('evoi', view, self.engine, self.response, self.seed,
                          {'horizon': 2, 'probe_pool': {'limit': 4, 'fast_utility_slack': .05}})
        x = torch.from_numpy(view.features.copy())
        with torch.no_grad():
            if action == 'S':
                model = self.updated_slow.head if self.system in ('adapt_S_only', 'adapt_S_and_E') else self.slow
                binding = ((self.seed, view.state.fingerprint, view.candidates_fingerprint),)
                cache = model.cache_history(view.history.detach().cpu(), view.mask.detach().cpu(), binding)
                delta = torch.cat([model.score_cached(x[i:i + 256][None], cache, binding)[0]
                                   for i in range(0, len(x), 256)])
            else:
                neighbors = self.engine.retrieval.request('memory', view.query, user=view.state.user_id,
                                                          served=sorted(served_items(view.state)))
                delta = self.memory(x, torch.from_numpy(aggregate(view.ids, neighbors, view.state.user_id)))
            scores = torch.sigmoid(torch.from_numpy(view.logits.copy()) + delta).numpy()
        require(np.isfinite(scores).all(), 'Nonfinite selected-resource output')
        return int(view.ids[np.lexsort((view.ids, -scores))[0]]), {
            'probe_interactions': 0, 'incremental_ms': (time.perf_counter() - start) * 1000}

    def recommend(self, state, prices=(.001, 0.), action=None):
        view = self.engine.build(state)
        features = router_features(cheap(view), state.request_step)
        columns = ['FSME'.index(a) for a in self.router.actions]
        costs = self.cost.predict([len(view.ids)])[:, columns]
        info = self.cost.predict_information([len(view.ids)])[:, columns]
        if action is None:
            choice, predictions = self.router.decide([features], costs, info, prices,
                                                     np.ones_like(costs, dtype=bool))
            action = choice[0]
        else:
            predictions = self.router.predict([features])
        item, details = self.select(action, view)
        require(item in view.available and item not in served_items(state), 'Invalid served item')
        return {'user': state.user_id, 'step': state.request_step, 'action': action, 'item': item,
                'predicted_returns': dict(zip(self.router.actions, predictions[0].tolist())),
                'details': details}

    def close(self):
        self.engine.close()
