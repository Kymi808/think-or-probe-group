from dataclasses import dataclass, replace
import numpy as np
from .types import HistoryEvent, UserEpisodeState, Source
from .validation import require

def append_reveal(state, item, utility):
    require(type(state) is UserEpisodeState, 'typed immutable state')
    require(0 <= utility <= 1 and item not in {e.item_id for e in state.revealed_events}, 'valid nonrepeat reveal')
    event = HistoryEvent(int(item), float(utility), Source.SMALL_MATRIX, observed_step=state.request_step, time_gap=0.0)
    return replace(state, request_step=state.request_step + 1, revealed_events=state.revealed_events + (event,))

def event_arrays(state):
    require(type(state) is UserEpisodeState, 'observed state only')
    events = (state.base_history + state.revealed_events)[-100:]
    ids = np.zeros((1, 100), np.int64)
    reward = np.zeros((1, 100), np.float32)
    mask = np.zeros((1, 100), bool)
    gaps = np.zeros((1, 100), np.float32)
    for j, e in enumerate(events):
        require(e.observed_reward is not None, 'no hidden response in encoding')
        ids[0, j] = int(e.item_id) + 1
        reward[0, j] = e.observed_reward
        mask[0, j] = True
        gaps[0, j] = 0.0 if j == 0 or e.time_gap is None else e.time_gap
    return {'item_ids': ids, 'observed_utilities': reward, 'valid_mask': mask, 'time_gaps': gaps}

@dataclass(frozen=True)
class DecisionView:
    state: UserEpisodeState
    ids: np.ndarray
    features: np.ndarray
    logits: np.ndarray
    scores: np.ndarray
    query: np.ndarray
    history: object
    mask: object
    available: frozenset
    candidates_fingerprint: str
    shared_ms: float

    @property
    def top(self):
        require(len(self.ids) > 0, 'empty pool has no fabricated action')
        return int(np.lexsort((self.ids, -self.scores))[0])
