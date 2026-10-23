import torch
from torch import nn
from .validation import require

class FastModel(nn.Module):

    def __init__(self, dimension, kind):
        super().__init__()
        require(kind in ('mlp', 'dcn'), 'unregistered Fast architecture')
        self.kind = kind
        self.deep = nn.Sequential(nn.Linear(dimension, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.cross = nn.ModuleList([nn.ModuleDict({'v': nn.Linear(dimension, 16, bias=False), 'u': nn.Linear(16, dimension, bias=False)}) for _ in range(2)] if kind == 'dcn' else [])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(dimension)) for _ in self.cross])
        self.output = nn.Linear(64 + (dimension if kind == 'dcn' else 0), 1)

    def forward(self, x):
        deep = self.deep(x)
        if self.kind == 'dcn':
            cross = x
            for layer, bias in zip(self.cross, self.biases):
                cross = x * (layer['u'](layer['v'](cross)) + bias) + cross
            deep = torch.cat((cross, deep), dim=-1)
        return self.output(deep).squeeze(-1)

    def utility(self, x):
        return torch.sigmoid(self(x))

def utility_mse(logits, target):
    require(logits.shape == target.shape and torch.isfinite(target).all().item() and ((target >= 0) & (target <= 1)).all().item(), 'genuine finite utility targets required')
    return torch.mean((torch.sigmoid(logits) - target) ** 2)
