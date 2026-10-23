from dataclasses import dataclass
import math
import torch
from torch import nn
from .validation import require

@dataclass(frozen=True)
class HistoryCache:
    owner: object
    binding: tuple
    versions: tuple
    training: bool
    mask: torch.Tensor
    mask_version: int
    kv: tuple

class SlowResidual(nn.Module):

    def __init__(self, kind, feature_dim=214):
        super().__init__()
        require(kind in ('din', 'dcat'), 'only preregistered Slow branches')
        self.kind = kind
        self.heads = 1 if kind == 'din' else 4
        self.query = nn.Linear(feature_dim, 64)
        self.layers = nn.ModuleList()
        for _ in range(1 if kind == 'din' else 2):
            layer = nn.ModuleDict({'q': nn.Linear(64, 64), 'k': nn.Linear(64, 64), 'v': nn.Linear(64, 64), 'out': nn.Linear(64, 64), 'norm': nn.LayerNorm(64)})
            if kind == 'dcat':
                layer['ffn'] = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
                layer['ffn_norm'] = nn.LayerNorm(64)
            self.layers.append(layer)
        self.output = nn.Linear(64, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def versions(self):
        return tuple(((id(p), p._version) for p in self.parameters()))

    def cache_history(self, history, mask, binding):
        require(type(history) is torch.Tensor and type(mask) is torch.Tensor, 'history tensors only; no response stores')
        require(history.ndim == 3 and history.shape[:2] == mask.shape and (history.shape[-1] == 64), 'frozen history representation shape')
        require(mask.dtype == torch.bool and bool(mask.any(1).all()) and (not history.requires_grad), 'frozen observed history and nonempty valid masks required')
        require(type(binding) is tuple and len(binding) == len(history), 'request/history bindings required')
        safe = history.masked_fill(~mask.unsqueeze(-1), 0)
        require(bool(torch.isfinite(safe).all()), 'finite observed history')
        return HistoryCache(self, binding, self.versions(), self.training, mask, mask._version, tuple(((l['k'](safe), l['v'](safe)) for l in self.layers)))

    def score_cached(self, features, cache, binding):
        require(type(features) is torch.Tensor and type(cache) is HistoryCache, 'candidate features and scoped cache only')
        require(cache.owner is self and cache.binding == binding and (cache.versions == self.versions()) and (cache.training == self.training) and (cache.mask._version == cache.mask_version), 'stale or foreign request/history/weights/mode/mask cache')
        require(features.ndim == 3 and features.shape[0] == len(binding) and (features.shape[-1] == self.query.in_features) and (not features.requires_grad), 'frozen candidate feature shape')
        q = self.query(features)
        b, c, _ = q.shape
        for layer, (k, v) in zip(self.layers, cache.kv):
            h, d = (self.heads, 64 // self.heads)
            query = layer['q'](q).reshape(b, c, h, d).transpose(1, 2)
            keys = k.reshape(b, -1, h, d).transpose(1, 2)
            values = v.reshape(b, -1, h, d).transpose(1, 2)
            logits = query @ keys.transpose(-2, -1) / math.sqrt(d)
            weights = logits.masked_fill(~cache.mask[:, None, None, :], float('-inf')).softmax(-1)
            attended = (weights @ values).transpose(1, 2).reshape(b, c, 64)
            q = layer['norm'](q + layer['out'](attended))
            if self.kind == 'dcat':
                q = layer['ffn_norm'](q + layer['ffn'](q))
        return self.output(q).squeeze(-1)

    def forward(self, features, history, mask, binding):
        return self.score_cached(features, self.cache_history(history, mask, binding), binding)

def composed_logits(fast_logits, delta):
    require(type(fast_logits) is torch.Tensor and type(delta) is torch.Tensor and (fast_logits.shape == delta.shape) and (not fast_logits.requires_grad), 'detached frozen Fast logits required')
    return fast_logits + delta
