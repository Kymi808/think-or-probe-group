"""Small learned-query pooling over observed causal sequence states."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .validation import require

class LearnedInterestPooling(nn.Module):

    def __init__(self, hidden_dim, interests):
        super().__init__()
        require(interests in (1, 2, 4), 'supported interest counts are 1/2/4')
        self.queries = nn.Parameter(torch.empty(interests, hidden_dim))
        nn.init.normal_(self.queries, std=1 / math.sqrt(hidden_dim))
        self.project = nn.Linear(hidden_dim, hidden_dim)
        nn.init.xavier_uniform_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, hidden, valid_mask):
        require(hidden.ndim == 3 and valid_mask.shape == hidden.shape[:2] and (valid_mask.dtype == torch.bool), 'interest pooling shape/mask mismatch')
        require(bool(valid_mask.any(1).all()), 'empty interest context')
        hidden = hidden.masked_fill(~valid_mask[..., None], 0)
        require(bool(torch.isfinite(hidden).all()), 'nonfinite observed state')
        attention = torch.einsum('md,btd->bmt', self.queries, hidden) / math.sqrt(hidden.shape[-1])
        weights = attention.masked_fill(~valid_mask[:, None, :], float('-inf')).softmax(-1)
        pooled = weights @ hidden
        return F.normalize(self.project(pooled), dim=-1)
