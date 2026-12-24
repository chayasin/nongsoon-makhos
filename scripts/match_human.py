"""
Compare settings of a style against opponents that play like people.

    python scripts/match_human.py --style explorer --set pressure=0 pressure=1 --seconds 60

An opponent draws its moves from a network cloned from a real player's games, and a glance of --glance nodes
keeps it from plain blunders. Every setting plays the same starting positions against the same opponents.
"""
import argparse
import concurrent.futures
import glob
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_g = {}


def init(names):
    import torch
    from engine.alphabeta import AlphaBeta
    from models.loader import load_model
    from play.styles import policy_of
    torch.set_num_threads(1)
    load = lambda f: policy_of(load_model(os.path.join(ROOT, 'models', f), device='cpu'))
    _g.update(us=AlphaBeta(), them=AlphaBeta(), usual=load('makhos_iter_162.pt'), people=[load(n) for n in names])


def person(state, policy, glance, rng):
    from play.board import moves, play, to_vector
    board = to_vector(state.board, state.current_player)
    outs, acts = moves(board)
    if len(acts) == 1:
        return play(state, outs[0])[1]
    logits = policy(board)[acts]
    _g['them'].reset()
    scores = _g['them'].analyse(board, max_nodes=glance)[1]
    looks = logits + np.maximum(scores - scores.max(), -500) / 25
    p = np.exp(looks - looks.max())
    return play(state, outs[rng.choice(len(acts), p=p / p.sum())])[1]


def pair(job):
    """The same start with both colours, for every setting. {setting: [score, unusual, moves]}"""
    from play.match import starting_positions
    from play.styles import choose, get_style
    k, start, style, settings, nodes, glance, end = job
    if time.time() > end:
        return None
    result = []
    for limits in settings:
        total = np.zeros(3)
        for side in (1, -1):
            state, rng = start.clone(), np.random.default_rng(k)
            policy = _g['people'][k % len(_g['people'])]
            for _ in range(200):
                over, winner = state.is_game_over()
                if over:
                    break
                if state.current_player == side:
                    d = choose(state, get_style(style, **limits), _g['us'], nodes, _g['usual'], random.Random(k))
                    total += (0, d.reason in ('unusual', 'sen'), d.reason != 'only move')
                    state = d.state
                else:
                    state = person(state, policy, glance, rng)
            else:
                winner = 0
            total[0] += (winner * side + 1) / 2
        result.append(total / 2)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--style', default='explorer')
    ap.add_argument('--set', nargs='+', default=['pressure=0', 'pressure=1'], help='comma-separated limits of the style')
    ap.add_argument('--nodes', type=int, default=3000, help='for our style; low, so that results are not all wins')
    ap.add_argument('--glance', type=int, default=1000)
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    from play.match import starting_positions
    names = sorted(os.path.basename(f) for f in glob.glob(os.path.join(ROOT, 'models', 'makhos_cloned_*.pt')))
    settings = [{k: float(v) for k, v in (x.split('=') for x in s.split(','))} for s in args.set]
    starts = starting_positions(2000, args.seed)
    order = np.random.default_rng(args.seed).permutation(len(starts))
    with concurrent.futures.ProcessPoolExecutor(args.workers, initializer=init, initargs=(names,)) as pool:
        end = time.time() + args.seconds + 15
        jobs = [(int(k), starts[k], args.style, settings, args.nodes, args.glance, end) for k in order]
        r = np.array([x for x in pool.map(pair, jobs) if x is not None])
    print(f"{args.style}, {args.nodes} nodes, against {len(names)} cloned players with {args.glance} nodes: {len(r)} pairs of games each")
    for i, s in enumerate(args.set):
        x, gain = r[:, i, 0], r[:, i, 0] - r[:, 0, 0]
        se = lambda v: 1.96 * v.std(ddof=1) / len(v) ** 0.5
        print(f"  {s:28} score {x.mean():.1%} +/- {se(x):.1%}" + (f" | against the first {gain.mean():+.1%} +/- {se(gain):.1%}" if i else '')
              + f" | {r[:, i, 1].mean():.1f} unusual moves or เซ่น of {r[:, i, 2].mean():.1f} choices")
