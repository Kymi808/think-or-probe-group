"""Immutable boundary objects. Provenance is supplied by trusted adapters."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping
from .fingerprints import fingerprint
from .validation import finite, frozen_mapping, identifier, integer, nonempty, require
Identifier = int | str

class Action(str, Enum):
    F = 'F'
    S = 'S'
    M = 'M'
    E = 'E'

class Source(str, Enum):
    BIG_MATRIX = 'big_matrix_auxiliary'
    SMALL_MATRIX = 'small_matrix'

class Split(str, Enum):
    AUXILIARY = 'auxiliary'
    META_TRAIN = 'meta_train'
    VALIDATION = 'validation'
    FINAL_TEST = 'final_test'

class Origin(str, Enum):
    STATIC = 'safe_static'
    BIG_HISTORY = 'big_history'
    REVEALED_HISTORY = 'revealed_history'
    FAST = 'fast'
    STATE = 'state'
    RETRIEVAL = 'shared_retrieval'
    SLOW = 'slow'
    MEMORY = 'memory'
    EXACT_ORACLE = 'exact_oracle'
    HIDDEN_RESPONSE = 'hidden_response'
    FUTURE = 'future'
    HELDOUT_AGGREGATE = 'heldout_response_aggregate'

@dataclass(frozen=True)
class Feature:
    value: float | int | str | bool | tuple
    origin: Origin
    available_before_action: bool = True
    cheap: bool = True
    observed_step: int | None = None
    fitted_on: frozenset[Split] = frozenset()

    def __post_init__(self):
        require(isinstance(self.origin, Origin), 'feature origin required')
        require(type(self.available_before_action) is bool and type(self.cheap) is bool, 'feature timing/cost flags must be booleans')
        values = self.value if isinstance(self.value, tuple) else (self.value,)
        for value in values:
            require(type(value) in (str, int, float, bool), 'feature values must be immutable scalars')
            if type(value) in (int, float):
                finite(value, 'feature')
        if self.observed_step is not None:
            integer(self.observed_step, 'observed step')
        object.__setattr__(self, 'fitted_on', frozenset(self.fitted_on))
        require(all((isinstance(split, Split) for split in self.fitted_on)), 'invalid fitting split')

def features(value):
    result = frozen_mapping(value)
    require(all((isinstance(item, Feature) for item in result.values())), 'features/metadata require explicit Feature provenance')
    return result

@dataclass(frozen=True)
class HistoryEvent:
    item_id: Identifier
    observed_reward: float | None
    source: Source
    observed_step: int | None = None
    static_features: Mapping[str, Feature] = field(default_factory=dict)
    time_gap: float | None = None

    def __post_init__(self):
        identifier(self.item_id)
        require(isinstance(self.source, Source), 'history source required')
        if self.observed_reward is not None:
            finite(self.observed_reward, 'observed reward')
            if self.source == Source.SMALL_MATRIX:
                integer(self.observed_step, 'Small-Matrix reveal step')
        if self.observed_step is not None:
            integer(self.observed_step, 'observed step')
        if self.time_gap is not None:
            finite(self.time_gap, 'time gap', 0)
        object.__setattr__(self, 'static_features', features(self.static_features))
        require(all((f.origin == Origin.STATIC for f in self.static_features.values())), 'historical static features must be static')

@dataclass(frozen=True)
class UserEpisodeState:
    user_id: Identifier
    base_history: tuple[HistoryEvent, ...]
    revealed_events: tuple[HistoryEvent, ...]
    request_step: int
    split: Split
    episode_id: str
    metadata: Mapping[str, Feature] = field(default_factory=dict)

    def __post_init__(self):
        identifier(self.user_id)
        integer(self.request_step, 'request step')
        require(isinstance(self.split, Split) and self.split != Split.AUXILIARY, 'episode split required')
        nonempty(self.episode_id, 'episode ID')
        object.__setattr__(self, 'base_history', tuple(self.base_history))
        object.__setattr__(self, 'revealed_events', tuple(self.revealed_events))
        object.__setattr__(self, 'metadata', features(self.metadata))
        from .leakage import LeakageGuard
        LeakageGuard.validate_state_before_action(self)

    @property
    def fingerprint(self):
        return fingerprint(self, namespace='v2.user_state')

@dataclass(frozen=True)
class InterestState:
    vectors: tuple[tuple[float, ...], ...]
    mask: tuple[bool, ...]
    checkpoint_fingerprint: str
    metadata: Mapping[str, Feature] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, 'vectors', tuple((tuple(row) for row in self.vectors)))
        object.__setattr__(self, 'mask', tuple(self.mask))
        require(bool(self.vectors) and len(self.vectors) == len(self.mask), 'interest mask shape')
        width = len(self.vectors[0])
        require(width > 0 and all((len(row) == width for row in self.vectors)), 'interest vector shape')
        require(all((type(flag) is bool for flag in self.mask)) and any(self.mask), 'interest mask')
        for row in self.vectors:
            for value in row:
                finite(value, 'interest vector')
        nonempty(self.checkpoint_fingerprint, 'checkpoint fingerprint')
        object.__setattr__(self, 'metadata', features(self.metadata))
        from .leakage import LeakageGuard
        LeakageGuard.validate_features(self.metadata)

@dataclass(frozen=True)
class Candidate:
    item_id: Identifier
    source_flags: frozenset[str]
    source_scores: Mapping[str, float] = field(default_factory=dict)
    source_ranks: Mapping[str, int] = field(default_factory=dict)
    eligibility: Mapping[str, Feature] = field(default_factory=dict)
    static_features: Mapping[str, Feature] = field(default_factory=dict)
    memory_score: float | None = None
    memory_query_id: str | None = None

    def __post_init__(self):
        identifier(self.item_id)
        object.__setattr__(self, 'source_flags', frozenset(self.source_flags))
        require(bool(self.source_flags), 'candidate source required')
        for name in self.source_flags:
            nonempty(name, 'source flag')
        for name in ('source_scores', 'source_ranks'):
            object.__setattr__(self, name, frozen_mapping(getattr(self, name)))
            require(set(getattr(self, name)) <= self.source_flags, 'undeclared candidate source')
        for value in self.source_scores.values():
            finite(value, 'source score')
        for value in self.source_ranks.values():
            integer(value, 'source rank', 1)
        object.__setattr__(self, 'eligibility', features(self.eligibility))
        object.__setattr__(self, 'static_features', features(self.static_features))
        if self.memory_score is not None:
            finite(self.memory_score, 'memory score')
            nonempty(self.memory_query_id, 'memory query ID')
        else:
            require(self.memory_query_id is None, 'memory query ID without score')
        from .leakage import LeakageGuard
        LeakageGuard.validate_candidate(self, after_memory_query=self.memory_score is not None)

@dataclass(frozen=True)
class CandidateSet:
    candidates: tuple[Candidate, ...]
    request_id: str
    episode_id: str
    eligibility_fingerprint: str
    source_fingerprint: str
    construction_policy_id: str

    def __post_init__(self):
        object.__setattr__(self, 'candidates', tuple(self.candidates))
        require(all((isinstance(c, Candidate) for c in self.candidates)), 'candidate type')
        require(len(self.item_ids) == len(set(self.item_ids)), 'duplicate candidate')
        for name in ('request_id', 'episode_id', 'eligibility_fingerprint', 'source_fingerprint', 'construction_policy_id'):
            nonempty(getattr(self, name), name)

    @property
    def item_ids(self):
        return tuple((candidate.item_id for candidate in self.candidates))

    @property
    def fingerprint(self):
        return fingerprint(self, namespace='v2.candidates')

@dataclass(frozen=True)
class RewardObservation:
    item_id: Identifier
    watch_ratio: float
    utility: float
    episode_step: int
    episode_id: str
    reward_transform_id: str
    source: Source = Source.SMALL_MATRIX
    available_after_serving: bool = True

    def __post_init__(self):
        identifier(self.item_id)
        finite(self.watch_ratio, 'watch ratio', 0)
        finite(self.utility, 'transformed utility')
        integer(self.episode_step, 'episode step')
        nonempty(self.episode_id, 'episode ID')
        nonempty(self.reward_transform_id, 'reward transform ID')
        require(self.source == Source.SMALL_MATRIX, 'reveal observations use Small Matrix')
        require(self.available_after_serving is True, 'feedback requires serving')
