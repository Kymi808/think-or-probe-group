import numpy as np
import torch
from torch import nn
from .validation import require
from .router_features import RouterFeatures

def matrix(features, names):
    require(all((type(f) is RouterFeatures for f in features)), 'typed cheap features only; no action-label/user lookup')
    values = []
    for row in features:
        d = row.as_values()
        require(set(d) == set(names), 'missing/extra router feature refused')
        values.append([d[n] for n in names])
    a = np.asarray(values, np.float64)
    require(a.ndim == 2 and np.isfinite(a).all(), 'finite cheap feature matrix')
    return a

def user_weights(users, state_weights=None):
    users = np.asarray(users)
    unique, count = np.unique(users, return_counts=True)
    lookup = dict(zip(unique, count))
    if state_weights is None:
        w = np.asarray([1 / lookup[u] for u in users])
    else:
        base = np.asarray(state_weights, float)
        require(base.shape == users.shape and np.isfinite(base).all() and (base > 0).all(), 'positive fixed exposure weights')
        totals = {u: base[users == u].sum() for u in unique}
        w = np.asarray([v / totals[u] for u, v in zip(users, base)])
    return w / w.mean()

def encode_targets(raw, kind):
    y = np.asarray(raw, np.float64).copy()
    if kind == 'gain_relative_F':
        y[:, 1:] -= y[:, :1]
    return y

def decode_targets(value, kind):
    y = np.asarray(value, np.float64).copy()
    if kind == 'gain_relative_F':
        y[:, 1:] += y[:, :1]
    return y

class Tree:
    """Deterministic weighted multi-output CART with user-count leaf constraints."""

    def __init__(self, depth, min_users):
        self.depth = depth
        self.min_users = min_users
        self.nodes = []

    def fit(self, x, y, users, weights):

        def grow(indices, level):
            w = weights[indices]
            yy = y[indices]
            mean = np.average(yy, axis=0, weights=w)
            node = {'value': mean.tolist()}
            position = len(self.nodes)
            self.nodes.append(node)
            if level >= self.depth or len(np.unique(users[indices])) < 2 * self.min_users:
                return position
            best = None
            for j in range(x.shape[1]):
                for cut in np.unique(np.quantile(x[indices, j], np.arange(1, 10) / 10)):
                    left = indices[x[indices, j] <= cut]
                    right = indices[x[indices, j] > cut]
                    if min(len(np.unique(users[left])), len(np.unique(users[right]))) < self.min_users:
                        continue
                    error = 0.0
                    for ix in (left, right):
                        mu = np.average(y[ix], axis=0, weights=weights[ix])
                        error += float(np.sum(weights[ix, None] * (y[ix] - mu) ** 2))
                    key = (error, j, float(cut))
                    if best is None or key < best[0]:
                        best = (key, left, right)
            if best is not None:
                (_, j, cut), left, right = best
                node.update(feature=j, threshold=cut, left=grow(left, level + 1), right=grow(right, level + 1))
            return position
        grow(np.arange(len(x)), 0)
        return self

    def predict(self, x):
        out = []
        for row in x:
            pos = 0
            while 'feature' in self.nodes[pos]:
                n = self.nodes[pos]
                pos = n['left'] if row[n['feature']] <= n['threshold'] else n['right']
            out.append(self.nodes[pos]['value'])
        return np.asarray(out)

class Router:

    def __init__(self, names, actions, recipe, center, scale, payload):
        require(actions[0] == 'F' and len(actions) >= 2 and (set(actions) <= {'F', 'S', 'M', 'E'}), 'explicit frozen resource heads')
        self.names = tuple(names)
        self.actions = tuple(actions)
        self.recipe = recipe
        self.center = np.asarray(center)
        self.scale = np.asarray(scale)
        self.payload = payload
        if recipe['kind'] == 'mlp':
            self.payload.requires_grad_(False).eval()

    def predict(self, features):
        x = (matrix(features, self.names) - self.center) / self.scale
        kind = self.recipe['kind']
        if kind == 'ridge':
            value = np.column_stack((np.ones(len(x)), x)) @ self.payload
        elif kind == 'tree':
            value = self.payload.predict(x)
        else:
            self.payload.eval()
            with torch.no_grad():
                value = self.payload(torch.from_numpy(x.astype(np.float32))).numpy()
        return decode_targets(value, self.recipe['target'])

    def decide(self, features, costs, information, prices, available):
        q = self.predict(features)
        costs = np.asarray(costs, float)
        info = np.asarray(information, float)
        mask = np.asarray(available, bool)
        require(costs.shape == info.shape == mask.shape == q.shape and np.isfinite(costs).all() and np.isfinite(info).all(), 'pre-action cost estimate alignment')
        require((costs >= 0).all() and (info >= 0).all() and mask.any(1).all(), 'finite nonnegative costs and executable action')
        value = q - prices[0] * costs - prices[1] * info
        choice = np.where(mask, value, -np.inf).argmax(1)
        return ([self.actions[i] for i in choice], q)
