import numpy as np

def canonical_search(index, query, item_ids, k):
    """Only search the supplied index; expand equal-score boundary, never scan vectors."""
    depth = min(k + 1, index.ntotal)
    while True:
        scores, rows = index.search(query, depth)
        valid = rows[0] >= 0
        ids, values = (item_ids[rows[0, valid]], scores[0, valid])
        order = np.lexsort((ids, -values))
        ids, values = (ids[order], values[order])
        _, positions = np.unique(ids, return_index=True)
        positions.sort()
        ids, values = (ids[positions], values[positions])
        if len(ids) <= k or depth == index.ntotal or values[k - 1] != values[k]:
            return ids[:k].copy()
        depth = min(index.ntotal, depth * 2)
