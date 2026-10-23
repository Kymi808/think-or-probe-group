import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Think-or-Probe recommendation and evaluation')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('verify', 'recommend', 'evaluate', 'train-router', 'train-component'):
        p = sub.add_parser(name)
        p.add_argument('--bundle', type=Path, required=True)
        if name != 'verify':
            p.add_argument('--seed', type=int, choices=(566, 567, 568), default=566)
        if name in ('recommend', 'evaluate', 'train-router'):
            p.add_argument('--horizon', type=int, choices=(2, 5, 10), default=5)
            p.add_argument('--actions', choices=('FSME', 'FS', 'FM', 'FE', 'FSE', 'FME', 'FSM'), default='FSME')
        if name in ('recommend', 'evaluate'):
            p.add_argument('--router-seed', type=int, choices=range(566, 571), default=566)
            p.add_argument('--compute-price', type=float, default=.001)
            p.add_argument('--information-price', type=float, default=0.)
        if name == 'recommend':
            p.add_argument('--user', type=int)
            p.add_argument('--system', choices=('original', 'adapt_S_only', 'adapt_E_only', 'adapt_S_and_E'), default='original')
            p.add_argument('--arm', choices=('fast_occupancy', 'resource_mixture'), default='fast_occupancy')
            p.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
            p.add_argument('--action', choices=tuple('FSME'))
            p.add_argument('--interactive', action='store_true')
            p.add_argument('--steps', type=int, default=5)
        if name == 'evaluate':
            p.add_argument('--checkpoint', type=Path)
        if name.startswith('train-'):
            p.add_argument('--output', type=Path, required=True)
        if name == 'train-router':
            p.add_argument('--recipe', choices=('linear_raw', 'linear_gain', 'tree3_gain', 'tree5_gain', 'mlp_raw', 'mlp_gain'), default='mlp_gain')
        if name == 'train-component':
            p.add_argument('--kind', required=True, choices=('fast', 'slow', 'memory', 'response', 'continuation'))
            p.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    from .settings import read_json, verify_bundle
    if args.command == 'verify':
        print(json.dumps({'verified_files': verify_bundle(args.bundle)}))
        return
    import torch
    torch.set_num_threads(1)
    from .runtime import Recommender
    if args.command == 'recommend':
        if not 1 <= args.steps <= 10:
            parser.error('--steps must be between 1 and 10')
        model = Recommender(args.bundle, args.seed, args.system, args.arm, args.horizon,
                            args.router_seed, args.actions, args.device)
        try:
            users = model.engine.users
            user = args.user if args.user is not None else min(int(u) for u, r in users.items() if r['partition'] == 'validation')
            state = model.engine.initial(user)
            from .state_ops import update
            for _ in range(args.steps if args.interactive else 1):
                result = model.recommend(state, (args.compute_price, args.information_price), args.action)
                print(json.dumps(result, indent=2, allow_nan=False))
                if not args.interactive:
                    break
                text = input('Observed utility [0,1], or q to stop: ').strip()
                if text.lower() == 'q':
                    break
                state = update(state, result['item'], float(text))
        finally:
            model.close()
    elif args.command == 'evaluate':
        from .evaluation import evaluate
        print(json.dumps(evaluate(args.bundle, args.seed, args.horizon, args.router_seed, args.actions,
                                  (args.compute_price, args.information_price), args.checkpoint), indent=2))
    else:
        from .training import load_training, fit_router, fit_component
        users = read_json(args.bundle / 'users.json')
        allowed = {int(u) for u, r in users.items() if r['partition'] == 'meta_train'}
        if args.command == 'train-router':
            data = load_training(args.bundle / f'training/router-{args.seed}-h{args.horizon}.npz', allowed)
            config = read_json(args.bundle / 'training.json')
            recipe = next(r for r in config['router_recipes'] if r['id'] == args.recipe)
            fit_router(data, recipe, config['features'], args.actions, args.seed, args.output)
            print(json.dumps({'checkpoint': str(args.output), 'recipe': args.recipe, 'training_users': len(set(data['users'].tolist()))}))
        else:
            print(json.dumps(fit_component(load_training(args.data, allowed), args.kind, args.seed, args.output)))
