"""Memory-only evidence after lookup, separated from the null-control path."""
import numpy as np
from .validation import require

def validate_neighbors(neighbors, user):
    require(type(neighbors) is dict and neighbors.get('kind') == 'hnsw_cross_user', 'oracle/non-serving neighbor evidence refused')
    n = len(neighbors['entry_ids'])
    require(n <= 128 and len(set(neighbors['entry_ids'])) == n, 'unique bounded entries')
    require(all((len(neighbors[k]) == n for k in ('similarities', 'source_users', 'next_items', 'rewards'))), 'payload alignment')
    require(user not in neighbors['source_users'], 'cross-user support only')
    require(np.isfinite(neighbors['similarities']).all() and np.isfinite(neighbors['rewards']).all(), 'finite evidence')
    require(all((0 <= v <= 1 for v in neighbors['rewards'])), 'transformed observed Big rewards only')

def null_features(count):
    x = np.zeros((count, 10), np.float32)
    x[:, 8] = 1.0
    return x

def weights(neighbors):
    sim = np.asarray(neighbors['similarities'], np.float64)
    if not len(sim):
        return sim
    w = np.exp((sim - sim.max()) / 0.05)
    return w / w.sum()

def aggregate(ids, neighbors, user):
    validate_neighbors(neighbors, user)
    x = null_features(len(ids))
    w = weights(neighbors)
    n = len(w)
    if not n:
        return x
    sim = np.asarray(neighbors['similarities'])
    items = np.asarray(neighbors['next_items'])
    rewards = np.asarray(neighbors['rewards'])
    x[:, 5] = n / 128.0
    x[:, 6] = 1.0 / np.sum(w * w) / 128.0
    x[:, 9] = sim.mean()
    for row, item in enumerate(ids):
        support = items == item
        count = int(support.sum())
        if count:
            x[row, :5] = [np.sum(w[support] * rewards[support]), w[support].sum(), count / 128.0, sim[support].max(), sim[support].mean()]
            x[row, 7:9] = [1.0, 0.0]
    return x

def expansion(primary, available, neighbors, user):
    validate_neighbors(neighbors, user)
    w = weights(neighbors)
    mass = {}
    for item, weight in zip(neighbors['next_items'], w):
        if item in available and item not in set(primary):
            mass[item] = mass.get(item, 0.0) + float(weight)
    return np.asarray(sorted(sorted(mass, key=lambda i: (-mass[i], i))[:32]), np.int64)
