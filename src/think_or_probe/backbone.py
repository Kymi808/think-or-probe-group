"""Response-aware causal Transformer fallback; no retrieval or ranking policy."""
import math
import torch
from torch import nn
from .validation import require
from .contracts import BackboneConfig, SequenceEncoderOutput

class ResponseAwareTokens(nn.Module):

    def __init__(self, config, item_categories):
        super().__init__()
        self.config = config
        require(item_categories.ndim == 2 and item_categories.shape[0] == config.item_count + 1, 'static category table shape')
        require(item_categories.dtype == torch.long and bool((item_categories >= 0).all()) and bool((item_categories <= config.category_count).all()), 'static category vocabulary')
        self.register_buffer('item_categories', item_categories.clone())
        self.item_embedding = nn.Embedding(config.item_count + 1, config.hidden_dim, padding_idx=0)
        self.category_embedding = nn.Embedding(config.category_count + 1, config.hidden_dim, padding_idx=0)
        self.response_embedding = nn.Linear(1, config.hidden_dim, bias=False)
        self.position_embedding = nn.Embedding(config.max_history, config.hidden_dim)
        self.time_embedding = nn.Linear(1, config.hidden_dim, bias=False) if config.use_time_gaps else None
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, item_ids, observed_utilities, valid_mask, time_gaps=None):
        require(item_ids.ndim == 2 and item_ids.shape == observed_utilities.shape == valid_mask.shape, 'history tensor shape mismatch')
        require(item_ids.dtype == torch.long and valid_mask.dtype == torch.bool, 'typed history indices/mask required')
        require(item_ids.shape[1] <= self.config.max_history, 'history exceeds frozen maximum')
        require(bool(valid_mask.any(dim=1).all()), 'empty histories must use an explicit cold-state policy')
        require(not bool((valid_mask[:, 1:] & ~valid_mask[:, :-1]).any()), 'history must be right-padded')
        require(bool(((item_ids > 0) & (item_ids <= self.config.item_count))[valid_mask].all()), 'unknown history item')
        require(bool(torch.isfinite(observed_utilities[valid_mask]).all()) and bool(((observed_utilities >= 0) & (observed_utilities <= 1))[valid_mask].all()), 'tokens require observed frozen primary utility')
        items = item_ids.masked_fill(~valid_mask, 0)
        rewards = observed_utilities.masked_fill(~valid_mask, 0)
        categories = self.item_categories[items]
        category_mask = categories.ne(0)
        static = self.category_embedding(categories).sum(dim=-2) / category_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        positions = torch.arange(item_ids.shape[1], device=item_ids.device)
        tokens = self.item_embedding(items) * math.sqrt(self.config.hidden_dim) + static + self.response_embedding(rewards.unsqueeze(-1)) + self.position_embedding(positions)
        if self.time_embedding is not None:
            require(time_gaps is not None and time_gaps.shape == item_ids.shape, 'time-gap tensor required')
            require(bool(torch.isfinite(time_gaps[valid_mask]).all()) and bool((time_gaps[valid_mask] >= 0).all()), 'invalid observed time gap')
            tokens = tokens + self.time_embedding(torch.log1p(time_gaps.masked_fill(~valid_mask, 0)).unsqueeze(-1))
        return self.dropout(self.norm(tokens)).masked_fill(~valid_mask.unsqueeze(-1), 0)

class CausalTransformer(nn.Module):
    architecture = 'v2.causal_transformer.response_aware.v1'

    def __init__(self, config: BackboneConfig, item_categories):
        super().__init__()
        self.config = config
        self.tokens = ResponseAwareTokens(config, item_categories)
        self.layers = nn.ModuleList((nn.TransformerEncoderLayer(config.hidden_dim, config.heads, dim_feedforward=config.hidden_dim * 4, dropout=config.dropout, activation='gelu', batch_first=True, norm_first=True) for _ in range(config.blocks)))
        self.final_norm = nn.LayerNorm(config.hidden_dim)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()

    def forward(self, item_ids, observed_utilities, valid_mask, time_gaps=None):
        hidden = self.tokens(item_ids, observed_utilities, valid_mask, time_gaps)
        causal = torch.ones(item_ids.shape[1], item_ids.shape[1], device=item_ids.device, dtype=torch.bool).triu(1)
        for layer in self.layers:
            hidden = layer(hidden, src_mask=causal, src_key_padding_mask=~valid_mask)
            hidden = hidden.masked_fill(~valid_mask.unsqueeze(-1), 0)
        hidden = self.final_norm(hidden).masked_fill(~valid_mask.unsqueeze(-1), 0)
        last_positions = valid_mask.sum(dim=1) - 1
        last = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_positions]
        return SequenceEncoderOutput(hidden, valid_mask, last, self.config.fingerprint)

    def encode_prefix(self, item_ids, observed_utilities, valid_mask, time_gaps=None):
        require(not self.training, 'prefix encoding requires eval mode')
        with torch.no_grad():
            return self(item_ids, observed_utilities, valid_mask, time_gaps)

    def next_item_logits(self, hidden):
        return hidden @ self.tokens.item_embedding.weight[1:].T

    def set_adaptation(self, mode, *, top_blocks=None):
        require(mode in {'fully_frozen', 'top_blocks', 'full_fine_tuning'}, 'unknown adaptation mode')
        require(mode == 'top_blocks' and type(top_blocks) is int and (1 <= top_blocks <= len(self.layers)) or (mode != 'top_blocks' and top_blocks is None), 'explicit valid top-block count required')
        for parameter in self.parameters():
            parameter.requires_grad_(mode == 'full_fine_tuning')
        if mode == 'top_blocks':
            for layer in list(self.layers)[-top_blocks:] + [self.final_norm]:
                for parameter in layer.parameters():
                    parameter.requires_grad_(True)
