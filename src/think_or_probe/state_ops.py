from dataclasses import replace
import numpy as np
from .types import HistoryEvent, Source, Feature, Origin
from .validation import require

def served_items(state):
    hidden = state.metadata.get('withheld_served_items')
    return frozenset((e.item_id for e in state.revealed_events)) | frozenset(hidden.value if hidden else ())

def update(state, item, utility, withhold=False):
    require(item not in served_items(state) and 0 <= utility <= 1, 'valid unserved observed item')
    metadata = dict(state.metadata)
    events = state.revealed_events
    if withhold:
        old = metadata.get('withheld_served_items')
        ids = tuple(old.value) if old else ()
        metadata['withheld_served_items'] = Feature(ids + (int(item),), Origin.STATE)
    else:
        events = events + (HistoryEvent(int(item), float(utility), Source.SMALL_MATRIX, observed_step=state.request_step, time_gap=0.0),)
    return replace(state, request_step=state.request_step + 1, revealed_events=events, metadata=metadata)

def cheap(view):
    scores = np.sort(view.scores)
    p = np.maximum(view.scores, 1e-12)
    p = p / p.sum()
    events = (view.state.base_history + view.state.revealed_events)[-100:]
    return {'fast_entropy': float(-np.sum(p * np.log(p))), 'fast_top_score_margin': float(scores[-1] - scores[-2]) if len(scores) > 1 else 0.0, 'history_length': float(len(events)), 'history_support': float(len({e.item_id for e in events})), 'retrieval_source_disagreement': float(np.mean(1 - view.features[:, 205])) if len(scores) else 0.0, 'ood_proxy': float(np.mean(1 - view.features[:, 206])) if len(scores) else 0.0, 'frequency_proxy': float(np.mean(view.features[:, 206])) if len(scores) else 0.0, 'interest_disagreement': 0.0}
