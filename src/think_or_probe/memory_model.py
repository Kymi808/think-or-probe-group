import torch
from torch import nn
from .validation import require

class ResidualHead(nn.Module):

    def __init__(self, kind):
        super().__init__()
        require(kind in ('m_rescore', 'control'), 'preregistered head')
        self.kind = kind
        self.hidden = nn.Sequential(nn.Linear(224, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.output = nn.Linear(64, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, fast_features, memory_features=None):
        require(type(fast_features) is torch.Tensor and fast_features.shape[-1] == 214, 'frozen Fast tensor required')
        if self.kind == 'control':
            require(memory_features is None, 'control rejects every bank-derived field')
            memory_features = fast_features.new_zeros((*fast_features.shape[:-1], 10))
            memory_features[..., 8] = 1
        else:
            require(type(memory_features) is torch.Tensor and memory_features.shape == (*fast_features.shape[:-1], 10), 'Memory feature shape')
        return self.output(self.hidden(torch.cat((fast_features, memory_features), -1))).squeeze(-1)

def composed(fast_logits, delta):
    require(not fast_logits.requires_grad, 'Fast logits must be frozen')
    return fast_logits + delta
