"""FAISS runs in a separate process from PyTorch."""
import json
import sys
from pathlib import Path

import faiss
import numpy as np

from .ann_math import canonical_search
from .memory_selection import admitted
from .settings import read_json


def main():
    root, seed = Path(sys.argv[1]), int(sys.argv[2])
    faiss.omp_set_num_threads(1)
    dense = faiss.read_index(str(root / f'indexes/dense-{seed}.faiss'))
    item_ids = np.load(root / f'indexes/item_ids-{seed}.npy')
    memory = None
    print(json.dumps({'ready': True}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request == {'close': True}:
            break
        query = np.asarray(request['query'], dtype=np.float32)
        if query.shape != (64,) or not np.isfinite(query).all():
            raise ValueError('Expected a finite 64-dimensional query')
        if request['kind'] == 'dense':
            answer = {'ids': canonical_search(dense, query[None], item_ids, 100).tolist()}
        elif request['kind'] == 'memory':
            if memory is None:
                graph = faiss.read_index(str(root / f'indexes/memory-{seed}.faiss'))
                payload = dict(np.load(root / 'memory/payloads.npz', allow_pickle=False))
                vectors = np.load(root / f'memory/vectors-{seed}.npy', mmap_mode='r')
                membership = np.load(root / 'memory/membership.npz', allow_pickle=False)['rows']
                availability = read_json(root / 'availability.json')
                memory = graph, payload, vectors, membership, availability
            graph, payload, vectors, membership, availability = memory
            user = int(request['user'])
            if str(user) not in availability:
                raise ValueError('User is outside the development population')
            served = frozenset(request['served'])
            available = frozenset(availability[str(user)]) - served
            _, local = graph.search(query[None], min(256, graph.ntotal))
            raw = membership[local[0][local[0] >= 0]]
            rows, scores, _, _ = admitted(raw, payload, vectors, query, user, available, served)
            answer = {k: payload[k][rows].tolist() for k in ('entry_ids', 'source_users', 'next_items', 'rewards')}
            answer.update(similarities=scores.tolist(), kind='hnsw_cross_user')
        else:
            raise ValueError('Unknown retrieval operation')
        print(json.dumps(answer), flush=True)


if __name__ == '__main__':
    main()
