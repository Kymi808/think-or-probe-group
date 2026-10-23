from dataclasses import dataclass
from typing import Any
from .validation import require
from .fingerprints import fingerprint

@dataclass(frozen=True)
class BackboneConfig:
    item_count: int
    category_count: int
    hidden_dim: int = 64
    blocks: int = 2
    heads: int = 4
    max_history: int = 100
    dropout: float = 0.1
    use_time_gaps: bool = False

    def __post_init__(self):
        require(all((type(n) is int and n > 0 for n in (self.item_count, self.category_count, self.hidden_dim, self.blocks, self.heads, self.max_history))), 'positive backbone dimensions required')
        require(self.hidden_dim % self.heads == 0, 'heads must divide hidden dimension')
        require(0 <= self.dropout < 1, 'invalid dropout')

    @property
    def fingerprint(self):
        return fingerprint(self, namespace='v2.backbone.config.v1')

@dataclass(frozen=True)
class SequenceEncoderOutput:
    hidden_states: Any
    valid_mask: Any
    last_state: Any
    backbone_config_fingerprint: str
