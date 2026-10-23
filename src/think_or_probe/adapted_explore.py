import time
import numpy as np
import torch
from .validation import require
from .state_ops import update, cheap
from .explore import safe_pool

def updated_probe(view, engine, response, continuation, variant, control, seed):
    require(variant in ('response_only', 'planning5', 'budget16', 'combined'), 'frozen updated Explore matrix')
    require(control in ('evoi', 'greedy', 'random_safe', 'uncertainty', 'novelty'), 'frozen matched Explore controls')
    budget = 16 if variant in ('budget16', 'combined') else 4
    planning = 5 if variant in ('planning5', 'combined') else 2
    start = time.perf_counter()
    pool = safe_pool(view, budget, 0.05)
    require(view.top in pool, 'shared utility-constrained pool includes exploit')
    p = response.distribution(view.features[pool], view.state.request_step)
    representatives = response.representatives.cpu().numpy()
    immediate = p @ representatives
    future = None
    if control == 'random_safe':
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(view.state.user_id), view.state.request_step, 20260922, budget]))
        j = int(rng.integers(len(pool)))
        probability = 1 / len(pool)
    else:
        probability = 1.0
        if control == 'greedy':
            score = immediate
        elif control == 'uncertainty':
            score = -np.sum(p * np.log(np.maximum(p, 1e-12)), 1)
        elif control == 'novelty':
            seen = [e.item_id for e in (view.state.base_history + view.state.revealed_events)[-100:]]
            score = 1 - np.max(engine.vectors[view.ids[pool]] @ engine.vectors[seen].T, 1) if seen else np.ones(len(pool))
        else:
            future = []
            for index, position in enumerate(pool):
                terms = []
                for reward in representatives:
                    hypothetical = update(view.state, int(view.ids[position]), float(reward))
                    nxt = engine.build(hypothetical)
                    require(len(nxt.ids) > 0, 'explicit hypothetical exhaustion; no invented utility')
                    if planning == 2:
                        value = float(response.mean(nxt.features[nxt.top:nxt.top + 1], hypothetical.request_step)[0])
                    else:
                        require(continuation is not None, 'bounded learned Fast-continuation model required')
                        with torch.no_grad():
                            value = float(continuation(torch.tensor([list(cheap(nxt).values())], dtype=torch.float32), hypothetical.request_step, 4)[0])
                    terms.append(value)
                future.append(float(p[index] @ np.asarray(terms)))
            score = immediate + np.asarray(future)
        j = int(np.lexsort((view.ids[pool], -score))[0])
    return (int(view.ids[pool[j]]), {'incremental_ms': (time.perf_counter() - start) * 1000, 'probe_interactions': 0 if control == 'greedy' else 1, 'variant': variant, 'control': control, 'selection_probability': probability, 'budget': budget, 'planning_horizon': planning, 'safe_items': view.ids[pool].tolist(), 'predicted_immediate': immediate.tolist(), 'response_probabilities': p.tolist(), 'response_bin_representatives': representatives.tolist(), 'predicted_future': future, 'quadrature_branches': len(pool) * 5 if control == 'evoi' else 0, 'hypothetical_only': True, 'learned_continuation': planning == 5 and control == 'evoi'})
