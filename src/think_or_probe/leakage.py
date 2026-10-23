"""H1: reject privileged information at explicit fitting/serving boundaries."""
from .types import Candidate, Feature, HistoryEvent, Origin, Source, Split
from .validation import require
PRIVILEGED = frozenset({Origin.SLOW, Origin.MEMORY, Origin.EXACT_ORACLE, Origin.HIDDEN_RESPONSE, Origin.FUTURE, Origin.HELDOUT_AGGREGATE})

class LeakageGuard:

    @staticmethod
    def validate_features(values, *, request_step=None, static_only=False):
        for feature in values.values():
            require(isinstance(feature, Feature), 'untyped feature provenance')
            require(feature.origin not in PRIVILEGED, 'privileged/hidden feature')
            require(feature.available_before_action, 'feature unavailable before action')
            require(not feature.fitted_on & {Split.VALIDATION, Split.FINAL_TEST}, 'held-out response-derived aggregate')
            if static_only:
                require(feature.origin == Origin.STATIC, 'candidate/static representation must be static')
            if feature.origin == Origin.REVEALED_HISTORY:
                require(request_step is not None and feature.observed_step is not None, 'revealed feature requires timing context')
            if feature.observed_step is not None:
                require(request_step is not None and feature.observed_step < request_step, 'unrevealed/future response feature')

    @staticmethod
    def validate_state_before_action(state):
        for event in state.base_history:
            require(isinstance(event, HistoryEvent) and event.source == Source.BIG_MATRIX, 'base history must be auxiliary Big-Matrix evidence')
            require(event.observed_reward is not None, 'base history must be observed')
            LeakageGuard.validate_features(event.static_features, static_only=True)
        previous_step = -1
        for event in state.revealed_events:
            require(isinstance(event, HistoryEvent) and event.source == Source.SMALL_MATRIX, 'revealed history must contain Small-Matrix observations')
            require(event.observed_reward is not None and event.observed_step is not None, 'unrevealed event in pre-action state')
            require(previous_step < event.observed_step < state.request_step, 'unrevealed/current/future or unordered response in pre-action state')
            previous_step = event.observed_step
            LeakageGuard.validate_features(event.static_features, static_only=True)
        LeakageGuard.validate_features(state.metadata, request_step=state.request_step)

    @staticmethod
    def validate_candidate(candidate, *, after_memory_query=False, memory_query_id=None):
        require(isinstance(candidate, Candidate), 'candidate type')
        LeakageGuard.validate_features(candidate.static_features, static_only=True)
        LeakageGuard.validate_features(candidate.eligibility, static_only=True)
        require(not candidate.source_flags & {'slow', 'oracle', 'exact_oracle', 'hidden_response', 'future'}, 'privileged candidate source')
        if candidate.memory_score is not None or 'memory' in candidate.source_flags:
            require(after_memory_query, 'memory results available only after selected M lookup')
            if memory_query_id is not None:
                require(candidate.memory_query_id == memory_query_id, 'wrong memory query provenance')

    @staticmethod
    def validate_router_features(router_features):
        from .router_features import RouterFeatures
        require(isinstance(router_features, RouterFeatures), 'RouterFeatures boundary required')
        router_features.validate()
