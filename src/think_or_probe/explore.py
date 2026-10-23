"""One-step finite-horizon EVOI; hypothetical branches have no response store."""
import time
import numpy as np
from .validation import require
from .state import append_reveal
POLICIES = ('exploit', 'random_safe', 'uncertainty', 'novelty', 'evoi')

def safe_pool(view, limit=8, slack=0.05):
    require(len(view.ids) > 0, 'exhausted exploit pool')
    order = np.lexsort((view.ids, -view.scores))[:limit]
    return order[view.scores[order] >= view.scores[view.top] - slack]

def choose(kind, view, engine, response, seed, protocol):
    require(kind in POLICIES, 'declared probe policy')
    pool = safe_pool(view, protocol['probe_pool']['limit'], protocol['probe_pool']['fast_utility_slack'])
    require(view.top in pool, 'exploit action retained by common safe pool')
    if kind == 'exploit':
        return (int(view.ids[view.top]), {'incremental_ms': 0.0, 'probe_interactions': 0, 'safe_items': view.ids[pool].tolist()})
    start = time.perf_counter()
    detail = {}
    if kind == 'random_safe':
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(view.state.user_id), view.state.request_step, 804]))
        pos = int(rng.choice(pool))
    elif kind == 'novelty':
        seen = [e.item_id for e in (view.state.base_history + view.state.revealed_events)[-100:]]
        distances = 1 - np.max(engine.vectors[view.ids[pool]] @ engine.vectors[seen].T, axis=1) if seen else np.ones(len(pool))
        pos = int(pool[np.lexsort((view.ids[pool], -distances))[0]])
    else:
        probabilities = response.distribution(view.features[pool])
        representatives = response.representatives.cpu().numpy()
        if kind == 'uncertainty':
            entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-12)), axis=1)
            pos = int(pool[np.lexsort((view.ids[pool], -entropy))[0]])
        else:
            require(protocol['horizon'] == 2, 'one-step planner exactly two total decisions')
            values = []
            future = []
            for j, ix in enumerate(pool):
                terms = []
                for reward in representatives:
                    hypothetical = append_reveal(view.state, int(view.ids[ix]), float(reward))
                    next_view = engine.build(hypothetical)
                    require(len(next_view.ids) > 0, 'hypothetical exhaustion must be explicit')
                    terms.append(float(response.mean(next_view.features[next_view.top:next_view.top + 1])[0]))
                f = float(probabilities[j] @ np.asarray(terms))
                future.append(f)
                values.append(float(probabilities[j] @ representatives) + f)
            pos = int(pool[np.lexsort((view.ids[pool], -np.asarray(values)))[0]])
            exploit_index = int(np.flatnonzero(pool == view.top)[0])
            detail = {'expected_total': values, 'expected_future': future, 'predicted_gain_vs_no_probe': float(max(values) - values[exploit_index]), 'quadrature_branches': len(pool) * len(representatives), 'hypothetical_only': True}
    return (int(view.ids[pos]), {'incremental_ms': (time.perf_counter() - start) * 1000, 'probe_interactions': 1, 'safe_items': view.ids[pool].tolist(), 'predicted_utility_floor': float(view.scores[view.top] - 0.05), **detail})
