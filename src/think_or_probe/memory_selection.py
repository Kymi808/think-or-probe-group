"""Fixed-discovery eligibility, with stable entry ties and no backfill."""
import numpy as np
from .validation import require

def admitted(discovered, payload, vectors, query, user, available, served=()):
    raw = np.asarray(discovered, dtype=np.int64)
    require(len(raw) <= 256 and np.all((raw >= 0) & (raw < len(vectors))), 'bounded valid discoveries')
    reasons = []
    seen = set()
    kept = []
    for row in raw:
        row = int(row)
        item = int(payload['next_items'][row])
        reason = 'duplicate_entry' if row in seen else 'same_user' if int(payload['source_users'][row]) == user else 'served' if item in served else 'unavailable' if item not in available else 'admitted'
        seen.add(row)
        reasons.append(reason)
        if reason == 'admitted':
            kept.append(row)
    ids = np.asarray(kept, np.int64)
    scores = np.sum(vectors[ids] * query, axis=1, dtype=np.float32)
    order = np.lexsort((payload['entry_ids'][ids], -scores))[:128]
    final = ids[order]
    return (final, scores[order], reasons, ids)
