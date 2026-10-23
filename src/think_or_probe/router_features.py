"""H9: the serving-time feature allow-list; no routing policy."""
from dataclasses import dataclass
from typing import Mapping
from .types import Feature, Origin, Split, features
from .validation import finite, integer, require
ROUTER_FEATURE_WHITELIST = frozenset({'fast_entropy', 'fast_top_score_margin', 'history_length', 'history_support', 'interest_disagreement', 'retrieval_source_agreement', 'retrieval_source_disagreement', 'calibration_proxy', 'ood_proxy', 'frequency_proxy', 'coldness'})
ROUTER_ORIGINS = frozenset({Origin.STATIC, Origin.BIG_HISTORY, Origin.REVEALED_HISTORY, Origin.FAST, Origin.STATE, Origin.RETRIEVAL})

@dataclass(frozen=True)
class RouterFeatures:
    values: Mapping[str, Feature]
    request_step: int

    def __post_init__(self):
        integer(self.request_step, 'router request step')
        object.__setattr__(self, 'values', features(self.values))
        self.validate()

    def validate(self):
        require(set(self.values) <= ROUTER_FEATURE_WHITELIST, 'router feature is not allow-listed')
        for feature in self.values.values():
            require(feature.origin in ROUTER_ORIGINS, 'privileged router feature provenance')
            require(feature.cheap and feature.available_before_action, 'router feature is not cheap/pre-action')
            require(not feature.fitted_on & {Split.VALIDATION, Split.FINAL_TEST}, 'held-out fitted router feature')
            if feature.origin == Origin.REVEALED_HISTORY:
                require(feature.observed_step is not None, 'missing reveal provenance')
            if feature.observed_step is not None:
                require(feature.observed_step < self.request_step, 'future/current feedback in router')
            finite(feature.value, 'router feature')

    def as_values(self):
        self.validate()
        return {name: feature.value for name, feature in self.values.items()}
