import math
import torch
from torch import nn
from .validation import require
from .fingerprints import fingerprint
from .contracts import SequenceEncoderOutput
from .backbone import ResponseAwareTokens
REFERENCE = 'e3738967fddab206d6eeb4fda433e7a7034dd8b1'

class SASRecNorm(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        variance = ((x - mean) ** 2).mean(-1, keepdim=True)
        return self.weight * ((x - mean) / torch.sqrt(variance + 1e-08)) + self.bias

class SASRecBlock(nn.Module):

    def __init__(self, dim, heads, dropout):
        super().__init__()
        require(dim % heads == 0, 'heads must divide width')
        self.heads = heads
        self.attention_norm = SASRecNorm(dim)
        self.ffn_norm = SASRecNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.ffn_in = nn.Linear(dim, dim)
        self.ffn_out = nn.Linear(dim, dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_dropout1 = nn.Dropout(dropout)
        self.ffn_dropout2 = nn.Dropout(dropout)
        for module in (self.query, self.key, self.value, self.ffn_in, self.ffn_out):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)

    def attention(self, queries, keys):
        b, n, e = queries.shape

        def heads(x):
            return x.reshape(b, n, self.heads, e // self.heads).transpose(1, 2)
        q, k, v = (heads(self.query(queries)), heads(self.key(keys)), heads(self.value(keys)))
        logits = q @ k.transpose(-1, -2) / math.sqrt(e // self.heads)
        key_mask = keys.abs().sum(-1).ne(0)[:, None, None, :]
        causal = torch.ones(n, n, device=keys.device, dtype=torch.bool).tril()
        logits = logits.masked_fill(~(key_mask & causal), -2 ** 32 + 1)
        probability = torch.softmax(logits, -1) * queries.abs().sum(-1).sign()[:, None, :, None]
        weighted = self.attention_dropout(probability) @ v
        return weighted.transpose(1, 2).reshape(b, n, e) + queries

    def feedforward(self, normalized_input):
        x = self.ffn_dropout1(torch.relu(self.ffn_in(normalized_input)))
        return self.ffn_dropout2(self.ffn_out(x)) + normalized_input

    def forward(self, x, valid_mask):
        attention = self.attention(self.attention_norm(x), x)
        return self.feedforward(self.ffn_norm(attention)).masked_fill(~valid_mask.unsqueeze(-1), 0)

class _SASRec(nn.Module):

    def _build_stack(self):
        c = self.config
        self.blocks = nn.ModuleList((SASRecBlock(c.hidden_dim, c.heads, c.dropout) for _ in range(c.blocks)))
        self.output_norm = SASRecNorm(c.hidden_dim)

    @property
    def identity_fingerprint(self):
        return fingerprint({'architecture': self.architecture, 'reference': REFERENCE, 'config': self.config.fingerprint}, namespace='v2.phase3d.backbone')

    def forward(self, item_ids, observed_utilities, valid_mask, time_gaps=None):
        x = self.tokens(item_ids, observed_utilities, valid_mask, time_gaps)
        for block in self.blocks:
            x = block(x, valid_mask)
        x = self.output_norm(x).masked_fill(~valid_mask.unsqueeze(-1), 0)
        last = x[torch.arange(len(x), device=x.device), valid_mask.sum(1) - 1]
        return SequenceEncoderOutput(x, valid_mask, last, self.identity_fingerprint)

    def encode_prefix(self, item_ids, observed_utilities, valid_mask, time_gaps=None):
        require(not self.training, 'prefix encoding requires eval mode')
        with torch.no_grad():
            return self(item_ids, observed_utilities, valid_mask, time_gaps)

    def next_item_logits(self, hidden):
        return hidden @ self.tokens.item_embedding.weight[1:].T

    def set_adaptation(self, mode, *, top_blocks=None):
        require(mode in {'fully_frozen', 'top_blocks', 'full_fine_tuning'}, 'unsupported adaptation')
        require(mode == 'top_blocks' and type(top_blocks) == int and (1 <= top_blocks <= len(self.blocks)) or (mode != 'top_blocks' and top_blocks is None), 'explicit top-block count required')
        for p in self.parameters():
            p.requires_grad_(mode == 'full_fine_tuning')
        if mode == 'top_blocks':
            for module in list(self.blocks)[-top_blocks:] + [self.output_norm]:
                for p in module.parameters():
                    p.requires_grad_(True)

class ResponseAwareSASRec(_SASRec):
    architecture = 'v2.response_aware_sasrec.v1'

    def __init__(self, config, item_categories):
        super().__init__()
        self.config = config
        self.tokens = ResponseAwareTokens(config, item_categories)
        for module in self.tokens.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
        self._build_stack()
