"""Updated-state component families; original checkpoints remain separate."""
import numpy as np
import torch
from torch import nn
from .validation import require
from .slow import SlowResidual
from .memory_model import ResidualHead
from .response import BIN_REPRESENTATIVES, response_bins

class UpdatedSlow(nn.Module):

    def __init__(self, null_history=False):
        super().__init__()
        self.null_history = bool(null_history)
        self.head = SlowResidual('dcat')

    def forward(self, features, history=None, mask=None, binding=None):
        require(type(features) is torch.Tensor and (not features.requires_grad), 'frozen original Fast features')
        if self.null_history:
            require(history is None and mask is None, 'null-history control cannot accept real additional history or mask')
            history = features.new_zeros((len(features), 1, 64))
            mask = torch.ones((len(features), 1), dtype=torch.bool, device=features.device)
        else:
            require(type(history) is torch.Tensor and type(mask) is torch.Tensor and (not history.requires_grad), 'observed frozen history required')
        require(type(binding) is tuple and len(binding) == len(features), 'per-request cache identity')
        return self.head(features, history, mask, binding)

def memory_mapping(values, kind, count=None):
    require(kind in ('full', 'global', 'none'), 'exact matched Memory family')
    if kind == 'none':
        require(values is None and type(count) is int, 'no-memory path must not accept bank-derived features')
        out = torch.zeros((count, 10))
        out[:, 8] = 1.0
        return out
    require(type(values) is torch.Tensor and values.ndim == 2 and (values.shape[1] == 10), 'original ten Memory fields')
    if kind == 'full':
        return values
    out = torch.zeros_like(values)
    out[:, 8] = 1.0
    out[:, [5, 6, 9]] = values[:, [5, 6, 9]]
    return out

class MatchedMemory(nn.Module):

    def __init__(self, kind):
        super().__init__()
        require(kind in ('full', 'global', 'none'), 'registered Memory variant')
        self.kind = kind
        self.head = ResidualHead('control' if kind == 'none' else 'm_rescore')

    def forward(self, features, memory=None):
        require(type(features) is torch.Tensor and (not features.requires_grad), 'frozen Fast features')
        if self.kind == 'none':
            require(memory is None, 'no-memory control cannot consume bank evidence')
            return self.head(features)
        return self.head(features, memory_mapping(memory, self.kind))

class UpdatedResponse(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(215, 64), nn.ReLU(), nn.Linear(64, 5))
        self.register_buffer('temperature', torch.tensor(1.0))
        self.register_buffer('representatives', torch.tensor(BIN_REPRESENTATIVES.copy()))

    def forward(self, x, depth):
        require(type(x) is torch.Tensor and x.ndim == 2 and (x.shape[1] == 214) and (not x.requires_grad), 'frozen candidate inputs only')
        d = torch.as_tensor(depth, dtype=x.dtype, device=x.device)
        if d.ndim == 0:
            d = d.expand(len(x))
        require(d.shape == (len(x),) and bool(((d >= 0) & (d <= 15)).all()), 'pre-action episode depth within frozen horizon')
        return self.net(torch.cat((x, d[:, None] / 15.0), 1))

    def distribution(self, x, depth):
        self.eval()
        with torch.no_grad():
            return torch.softmax(self(torch.from_numpy(x.copy()), depth) / self.temperature, 1).numpy()

    def mean(self, x, depth):
        return self.distribution(x, depth) @ self.representatives.cpu().numpy()

class ContinuationModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
        self.register_buffer('center', torch.zeros(8))
        self.register_buffer('scale', torch.ones(8))

    def forward(self, cheap, depth, remaining):
        require(type(cheap) is torch.Tensor and cheap.ndim == 2 and (cheap.shape[1] == 8) and (not cheap.requires_grad), 'frozen cheap observed state features only')
        d = torch.as_tensor(depth, dtype=cheap.dtype, device=cheap.device).expand(len(cheap))
        h = torch.as_tensor(remaining, dtype=cheap.dtype, device=cheap.device).expand(len(cheap))
        require(bool(((d >= 0) & (d <= 15) & (h >= 1) & (h <= 9)).all()), 'bounded continuation input')
        x = torch.cat(((cheap - self.center) / self.scale, d[:, None] / 15.0, h[:, None] / 9.0), 1)
        return torch.sigmoid(self.net(x).squeeze(-1)) * h

def response_quality(probabilities, truth, representatives):
    p = np.asarray(probabilities)
    y = np.asarray(truth)
    labels = np.searchsorted([0.25, 0.5, 0.75, 1.0], y, side='right')
    require(p.shape == (len(y), 5) and np.allclose(p.sum(1), 1) and (p >= 0).all(), 'probability distribution semantics')
    onehot = np.eye(5)[labels]
    pred = p @ np.asarray(representatives)
    confidence = p.max(1)
    correct = (p.argmax(1) == labels).astype(float)
    bins = np.minimum((confidence * 10).astype(int), 9)
    calibration = []
    ece = 0.0
    for j in range(10):
        mask = bins == j
        count = int(mask.sum())
        if count:
            expected = float(confidence[mask].mean())
            actual = float(correct[mask].mean())
            ece += count / len(y) * abs(expected - actual)
            calibration.append({'bin': j, 'count': count, 'confidence': expected, 'accuracy': actual})
        else:
            calibration.append({'bin': j, 'count': 0, 'confidence': None, 'accuracy': None})
    return {'nll': float(-np.log(np.maximum(p[np.arange(len(y)), labels], 1e-12)).mean()), 'brier': float(np.mean(np.sum((p - onehot) ** 2, 1))), 'utility_mse': float(np.mean((pred - y) ** 2)), 'count': len(y), 'ECE_10_equal_confidence_bins': ece, 'confidence_bins': calibration, 'predicted_mean_utility': float(pred.mean()), 'observed_mean_utility': float(y.mean())}
