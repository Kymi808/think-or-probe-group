"""Bounded response distribution with training-only temperature calibration."""
import numpy as np
import torch
from torch import nn
from .validation import require
BIN_REPRESENTATIVES = np.asarray([0.125, 0.375, 0.625, 0.875, 1.0], np.float32)

def response_bins(y):
    require(bool(torch.isfinite(y).all()) and bool(((y >= 0) & (y <= 1)).all()), 'observed bounded utilities')
    return torch.bucketize(y, torch.tensor([0.25, 0.5, 0.75, 1.0], device=y.device), right=True)

class ResponseModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(214, 64), nn.ReLU(), nn.Linear(64, 5))
        self.register_buffer('temperature', torch.tensor(1.0))
        self.register_buffer('representatives', torch.tensor(BIN_REPRESENTATIVES.copy()))

    def forward(self, x):
        require(type(x) is torch.Tensor and x.ndim == 2 and (x.shape[1] == 214) and bool(torch.isfinite(x).all()), 'admissible Fast features only')
        return self.net(x)

    def distribution(self, x):
        self.eval()
        with torch.no_grad():
            return torch.softmax(self(torch.from_numpy(x.copy())) / self.temperature, dim=1).numpy()

    def mean(self, x):
        return self.distribution(x) @ self.representatives.cpu().numpy()

def calibration(probabilities, utilities, representatives):
    y = np.asarray(utilities)
    p = np.asarray(probabilities)
    pred = p @ representatives
    labels = np.searchsorted([0.25, 0.5, 0.75, 1.0], y, side='right')
    rows = []
    ece = 0.0
    for b in range(10):
        mask = np.minimum((pred * 10).astype(int), 9) == b
        if mask.any():
            a = float(pred[mask].mean())
            v = float(y[mask].mean())
            ece += float(mask.mean()) * abs(a - v)
            rows.append({'bin': b, 'count': int(mask.sum()), 'predicted': a, 'observed': v})
    return {'nll': float(-np.log(np.maximum(p[np.arange(len(y)), labels], 1e-12)).mean()), 'mse': float(np.mean((pred - y) ** 2)), 'ece': ece, 'bins': rows, 'pairs': len(y)}
