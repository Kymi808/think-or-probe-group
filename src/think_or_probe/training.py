"""Optional CPU fitting on prepared, user-separated training data."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .router import Tree, user_weights, encode_targets
from .fast import FastModel, utility_mse
from .components import UpdatedSlow, UpdatedResponse, ContinuationModel, MatchedMemory
from .response import response_bins
from .validation import require


def load_training(path, allowed_users):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    require(str(data['partition']) == 'meta_train', 'Training rejects validation and final-test data')
    require(len(data['users']) > 0 and set(map(int, data['users'])) <= set(allowed_users),
            'Training users must belong to the permitted population')
    require(all(np.isfinite(a).all() for a in data.values() if np.issubdtype(a.dtype, np.number)),
            'Nonfinite training data')
    return data


def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.partial-{os.getpid()}')
    try:
        with temporary.open('xb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def fit_router(data, recipe, names, actions, seed, output):
    require(str(data['partition']) == 'meta_train', 'Router fitting is training-only')
    x = np.asarray(data['features'], np.float64)
    users = np.asarray(data['users'], np.int64)
    columns = ['FSME'.index(a) for a in actions]
    raw = np.asarray(data['returns'], np.float64)[:, columns]
    require(x.shape == (len(users), len(names)) and raw.shape == (len(users), len(actions)), 'Training shape mismatch')
    weights = user_weights(users)
    center = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights))
    scale = np.where(scale > 0, scale, 1.)
    x = (x - center) / scale
    y = encode_targets(raw, recipe['target'])
    torch.manual_seed(seed)
    if recipe['kind'] == 'ridge':
        xx = np.column_stack((np.ones(len(x)), x))
        penalty = np.eye(xx.shape[1]) * recipe['alpha']
        penalty[0, 0] = 0
        coefficients = np.linalg.solve(xx.T @ (weights[:, None] * xx) + penalty,
                                       xx.T @ (weights[:, None] * y))
        payload = {'coefficients': torch.tensor(coefficients)}
    elif recipe['kind'] == 'tree':
        tree = Tree(recipe['depth'], recipe['minimum_leaf_users']).fit(x, y, users, weights)
        payload = {'nodes': tree.nodes}
    else:
        model = nn.Sequential(nn.Linear(len(names), 32), nn.ReLU(), nn.Linear(32, 16),
                              nn.ReLU(), nn.Linear(16, len(actions)))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        xt, yt, wt = [torch.tensor(a, dtype=torch.float32) for a in (x, y, weights)]
        for epoch in range(recipe['epochs']):
            order = np.random.default_rng(seed + epoch).permutation(len(x))
            for start in range(0, len(x), 256):
                ix = order[start:start + 256]
                optimizer.zero_grad(set_to_none=True)
                loss = (((model(xt[ix]) - yt[ix]) ** 2).mean(1) * wt[ix]).sum() / wt[ix].sum()
                require(bool(torch.isfinite(loss)), 'Nonfinite router loss')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
        payload = {'state_dict': model.state_dict()}
    save_new(output, {'recipe': recipe, 'actions': list(actions), 'names': names,
                      'center': torch.tensor(center), 'scale': torch.tensor(scale), 'payload': payload})


def fit_component(data, kind, seed, output, epochs=10):
    """Fit a head from detached prepared features; the encoder stays frozen.

    Residual data: features [N,214], labels [N], logits [N], users [N].
    Slow also requires history [N,T,64] and mask [N,T]. Memory needs memory
    [N,10]. Response needs depth [N]. Continuation uses cheap [N,8], depth,
    remaining [N], and total-return labels. Response/continuation calibration
    users are separated before fitting.
    """
    require(str(data['partition']) == 'meta_train', 'Component fitting is training-only')
    torch.manual_seed(seed)
    factories = {'fast': lambda: FastModel(214, 'dcn'), 'slow': UpdatedSlow,
                 'memory': lambda: MatchedMemory('full'), 'response': UpdatedResponse,
                 'continuation': ContinuationModel}
    require(kind in factories, 'Unknown component')
    model = factories[kind]()
    users = np.asarray(data['users'])
    ordered = sorted(set(map(int, users)), key=lambda u: hashlib.sha256(f'calibration:{u}'.encode()).digest())
    calibration_users = set(ordered[-max(1, int(np.ceil(.2 * len(ordered)))):]) if kind in ('response', 'continuation') else set()
    train = np.flatnonzero(~np.isin(users, list(calibration_users)))
    calibration = np.flatnonzero(np.isin(users, list(calibration_users)))
    require(len(train) > 0, 'At least one fitting user is required')
    arrays = {k: torch.from_numpy(v.copy()).detach() for k, v in data.items()
              if k not in ('partition', 'users') and v.dtype.kind in 'fibu'}
    require(all(t.device.type == 'cpu' and not t.requires_grad for t in arrays.values()), 'Detached CPU inputs required')
    if kind == 'response':
        bins = response_bins(arrays['labels'][train])
        for b in range(5):
            if bool((bins == b).any()):
                model.representatives[b] = arrays['labels'][train][bins == b].mean()
    if kind == 'continuation':
        x = arrays['cheap'][train].float()
        model.center.copy_(x.mean(0))
        model.scale.copy_(x.std(0, correction=0).clamp_min(1e-8))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    batch_size = 1024 if kind == 'response' else 8
    losses = []
    for epoch in range(epochs):
        order = np.random.default_rng(seed + epoch).permutation(train)
        model.train()
        total = 0.
        for start in range(0, len(order), batch_size):
            ix = order[start:start + batch_size]
            target = arrays['labels'][ix].float()
            optimizer.zero_grad(set_to_none=True)
            if kind == 'fast':
                loss = utility_mse(model(arrays['features'][ix].float()), target)
            elif kind == 'response':
                loss = nn.functional.cross_entropy(model(arrays['features'][ix].float(), arrays['depth'][ix]), response_bins(target))
            elif kind == 'continuation':
                prediction = model(arrays['cheap'][ix].float(), arrays['depth'][ix], arrays['remaining'][ix])
                loss = ((prediction - target) ** 2).mean()
            else:
                x = arrays['features'][ix].float()
                if kind == 'slow':
                    delta = model(x[:, None], arrays['history'][ix].float(), arrays['mask'][ix].bool(), tuple(map(int, ix)))[:, 0]
                else:
                    delta = model(x, arrays['memory'][ix].float())
                loss = utility_mse(arrays['logits'][ix].float() + delta, target)
            require(bool(torch.isfinite(loss)), 'Nonfinite component loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += float(loss.detach()) * len(ix)
        losses.append(total / len(order))
    if kind == 'response':
        require(len(calibration) > 0, 'Response calibration needs separate training users')
        model.eval()
        with torch.no_grad():
            logits = model(arrays['features'][calibration].float(), arrays['depth'][calibration])
            labels = response_bins(arrays['labels'][calibration])
            temperatures = [.5, .75, 1., 1.5, 2.]
            scores = [float(nn.functional.cross_entropy(logits / t, labels)) for t in temperatures]
            model.temperature.fill_(temperatures[int(np.argmin(scores))])
    save_new(output, model.state_dict())
    return {'epochs': epochs, 'training_users': len(set(users[train])),
            'calibration_users': len(calibration_users), 'final_loss': losses[-1]}
