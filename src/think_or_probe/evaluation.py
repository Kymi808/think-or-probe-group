"""Evaluate router choices against saved matched first-resource outcomes."""
import numpy as np

from .runtime import load_router, router_features
from .costs import CostEstimator
from .settings import read_json, bundle_path
from .validation import require


def evaluate(root, seed=566, horizon=5, router_seed=566, actions='FSME', prices=(.001, 0.), checkpoint=None):
    registry = read_json(root / 'routers.json')
    entry = next(e for e in registry if (e['system'], e['arm'], e['component_seed'], e['horizon'], e['router_seed'], ''.join(e['actions'])) ==
                 ('original', 'fast_occupancy', seed, horizon, router_seed, actions))
    router = load_router(checkpoint or bundle_path(root, entry['checkpoint']))
    require(''.join(router.actions) == actions, 'Checkpoint action set does not match evaluation')
    cost = CostEstimator.from_record(entry['cost_model'])
    with np.load(root / f'evaluation/original-{seed}-h{horizon}.npz', allow_pickle=False) as z:
        data = dict(z)
    require(str(data['partition']) == 'validation', 'Evaluation requires the held-out validation partition')
    users = data['users']
    names = read_json(root / 'config.json')['router_features']
    features = [router_features(dict(zip(names, row)), int(step)) for row, step in zip(data['features'], data['prefixes'])]
    columns = ['FSME'.index(a) for a in router.actions]
    choices, _ = router.decide(features, cost.predict(data['candidate_counts'])[:, columns],
                               cost.predict_information(data['candidate_counts'])[:, columns], prices,
                               np.ones((len(users), len(columns)), bool))
    chosen = np.asarray(['FSME'.index(a) for a in choices])
    rows = np.arange(len(users))
    def macro(values):
        return float(np.mean([values[users == u].mean() for u in np.unique(users)]))
    reward = data['returns'][rows, chosen]
    measured_cost = data['costs'][rows, chosen]
    information = data['information'][rows, chosen]
    return {'evaluation': 'one resource followed by Fast; saved matched outcomes',
            'component_seed': seed, 'router_seed': router_seed, 'horizon': horizon,
            'users': len(np.unique(users)), 'states': len(users), 'prices': list(prices),
            'mean_return': macro(reward), 'difference_vs_fast': macro(reward - data['returns'][:, 0]),
            'mean_compute_ms': macro(measured_cost), 'mean_probes': macro(information),
            'net_objective': macro(reward - prices[0] * measured_cost - prices[1] * information),
            'action_rates': {a: float(np.mean(chosen == i)) for i, a in enumerate('FSME')},
            'scope': 'development validation; not independent confirmation; saved costs are not current serving latency'}
