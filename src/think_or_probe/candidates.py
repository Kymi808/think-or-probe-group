"""Label-blind shared sources, union and exact Fast feature allow-list."""
from dataclasses import dataclass
import numpy as np
from .validation import require
from .settings import SOURCES, array_hash

@dataclass(frozen=True)
class AdmissibleInputs:
    query: np.ndarray
    vectors: np.ndarray
    counts: np.ndarray
    transitions: np.ndarray
    category_table: np.ndarray
    history_items: np.ndarray
    history_utilities: np.ndarray
    available: frozenset
    served: frozenset = frozenset()

    def validate(self):
        require(type(self) is AdmissibleInputs, 'admissible evidence required')
        require(len(self.history_items) == len(self.history_utilities), 'history mismatch')
        require(not set(map(int, self.history_items)) & self.available, 'Big/Small pair-disjointness violated')
        require(np.isfinite(self.query).all() and np.isfinite(self.history_utilities).all(), 'finite evidence required')

def require_inputs(inputs):
    require(type(inputs) is AdmissibleInputs, 'response capability cannot enter candidate/feature API')
    inputs.validate()

def rule_scores(inputs):
    require_inputs(inputs)
    counts = inputs.counts.astype(np.float64)
    covis = inputs.transitions[int(inputs.history_items[-1])].astype(np.float64) if len(inputs.history_items) else np.zeros(len(counts))
    covis += counts / (counts.max() + 1.0)
    table = inputs.category_table
    affinity = np.zeros(table.shape[1], dtype=np.float64)
    if len(inputs.history_items):
        rows = table[inputs.history_items]
        n = (rows.sum(1) > 0).sum()
        if n:
            affinity = rows.sum(0) / n
    category = table @ affinity
    return {'co_visitation': covis, 'popularity': counts, 'category': category}

def top_source(scores, depth=100):
    require(type(scores) is np.ndarray and scores.ndim == 1 and np.isfinite(scores).all(), 'safe source scores required')
    ids = np.arange(len(scores))
    order = np.lexsort((ids, -scores))[:depth]
    return (order, scores[order])

@dataclass(frozen=True)
class CandidateRows:
    ids: np.ndarray
    flags: np.ndarray
    raw: np.ndarray
    normalized: np.ndarray
    ranks: np.ndarray

    @property
    def fingerprint(self):
        return ':'.join((array_hash(x) for x in (self.ids, self.flags, self.raw, self.normalized, self.ranks)))

def union_candidates(source_lists, available, served=frozenset()):
    require(type(source_lists) is dict and set(source_lists) == set(SOURCES), 'exact source allow-list required')
    require(type(available) is frozenset and type(served) is frozenset, 'structural eligibility required')
    maps = []
    for name in SOURCES:
        pair = source_lists[name]
        require(type(pair) is tuple and len(pair) == 2, 'source list required')
        ids, scores = pair
        require(type(ids) is np.ndarray and type(scores) is np.ndarray and (ids.ndim == scores.ndim == 1) and (len(ids) == len(scores)) and (len(ids) <= 100) and np.isfinite(scores).all(), 'invalid source')
        require(len(set(map(int, ids))) == len(ids) and (ids >= 0).all(), 'unique source IDs required')
        span = float(np.ptp(scores)) if len(scores) else 0.0
        normalized = (scores - scores.min()) / span if span else np.zeros(len(scores))
        maps.append({int(i): (float(s), float(n), rank) for rank, (i, s, n) in enumerate(zip(ids, scores, normalized), 1)})
    ids = np.array(sorted(set().union(*(set(m) for m in maps)) & available - served), dtype=np.int64)
    flags = np.zeros((len(ids), 4), dtype=bool)
    raw = np.zeros((len(ids), 4), dtype=np.float64)
    normalized = raw.copy()
    ranks = np.full((len(ids), 4), 101, dtype=np.int16)
    for row, item in enumerate(ids):
        for source, mapping in enumerate(maps):
            if int(item) in mapping:
                flags[row, source] = True
                raw[row, source], normalized[row, source], ranks[row, source] = mapping[int(item)]
    return CandidateRows(ids, flags, raw, normalized, ranks)

def build_features(inputs, candidates, scores, feature_names):
    require_inputs(inputs)
    require(type(candidates) is CandidateRows and type(scores) is dict and (set(scores) == set(SOURCES[1:])), 'safe candidate/source data required')
    ids = candidates.ids
    q = np.broadcast_to(inputs.query, (len(ids), 64))
    e = inputs.vectors[ids]
    features = {**{f'query_{i}': q[:, i] for i in range(64)}, **{f'item_{i}': e[:, i] for i in range(64)}, **{f'product_{i}': (q * e)[:, i] for i in range(64)}, 'dot': np.sum(q * e, axis=1)}
    for col, source in enumerate(SOURCES):
        features.update({source + '_flag': candidates.flags[:, col], source + '_normalized_score': candidates.normalized[:, col], source + '_scaled_rank': candidates.ranks[:, col] / 101.0})
    history = inputs.history_utilities
    features.update(overlap=candidates.flags.sum(1) / 4.0, log_popularity=np.log1p(scores['popularity'][ids]) / max(1.0, np.log1p(scores['popularity'].max())), log_co_visitation=np.log1p(scores['co_visitation'][ids]) / max(1.0, np.log1p(scores['co_visitation'].max())), category_affinity=scores['category'][ids], category_missing=inputs.category_table[ids].sum(1) == 0, history_length=np.full(len(ids), len(history) / 100.0), history_distinct=np.full(len(ids), len(set(inputs.history_items)) / 100.0), history_mean_utility=np.full(len(ids), float(history.mean()) if len(history) else 0.0), history_std_utility=np.full(len(ids), float(history.std()) if len(history) else 0.0))
    return feature_matrix(features, feature_names)

def feature_matrix(values, feature_names):
    require(type(values) is dict and set(values) == set(feature_names), 'Fast feature allow-list violation')
    require(all((type(v) is np.ndarray for v in values.values())), 'numeric feature arrays required')
    matrix = np.stack([values[k] for k in feature_names], axis=1).astype(np.float32)
    require(np.isfinite(matrix).all(), 'nonfinite Fast features')
    return matrix
