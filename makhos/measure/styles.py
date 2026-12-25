"""
Measure each style against Master with the same engine and the same number of nodes.

    python -m makhos.measure.styles --pairs 50 --nodes 20000
    python -m makhos.measure.styles --calibrate        # how scores relate to results, for styles.SCORE_SCALE

Half of the starting positions are random openings, half come from the middle-game book. Each is
played twice with colours swapped. Games end when the tablebase covers the position.
"""
import os
import argparse
import concurrent.futures
import math
import random

import numpy as np
from makhos.paths import MODELS
from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import DECIDED, AlphaBeta
from makhos.play.board import to_vector
from makhos.play.styles import STYLES, choose, get_style, policy_of
from makhos.neural.env import MakhosEnv
from makhos.neural import curriculum

MAX_PLIES = 200
_engine = _usual = None


def _init(path):
    global _engine, _usual
    import torch
    from makhos.neural.loader import load_model
    torch.set_num_threads(1)
    _engine = AlphaBeta()
    _usual = policy_of(load_model(path))


def play(job):
    """Play one game. Returns the style's score, a summary of each side's decisions, and (score, result) pairs."""
    style, state, side, nodes, seed = job
    rng = random.Random(seed)
    decisions = {side: [], -side: []}
    for _ in range(MAX_PLIES):
        exact = tb.probe(_engine.table, to_vector(state.board, state.current_player))
        if exact is not None:
            winner = exact * state.current_player
            break
        over, winner = state.is_game_over()
        if over:
            break
        player = state.current_player
        d = choose(state, style if player == side else 'master', _engine, nodes, _usual, rng)
        decisions[player].append(d)
        state = d.state
    else:
        winner = 0
    pairs = [(d.score, (winner * p + 1) / 2) for p in decisions for d in decisions[p] if d.score is not None]
    return (winner * side + 1) / 2, _describe(decisions[side]), _describe(decisions[-side]), pairs


def _describe(decisions):
    """(free choices, sacrifices, big ones, unusual moves, score given up, total depth, sacrifices in open games)"""
    free = [d for d in decisions if d.reason != 'only move']
    real = [d.sacrifice for d in free if d.sacrifice and d.sacrifice.real]
    undecided = [d.sacrifice for d in free if abs(d.score) <= DECIDED and d.sacrifice and d.sacrifice.real]
    return (len(free), len(real), sum(s.beautiful for s in real), sum(d.reason == 'unusual' for d in free),
            sum(d.drop for d in free if abs(d.score) <= DECIDED), sum(d.depth for d in free),
            len(undecided), sum(s.beautiful for s in undecided))


def starting_positions(count, seed):
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    states = []
    while len(states) < (count + 1) // 2:
        env = MakhosEnv()
        for _ in range(6):
            env.step(int(rng.choice(np.flatnonzero(env.get_legal_action_mask()))))
        states.append(env.state)
    book = curriculum.load_midgame_book()
    return states + [e.state for e in curriculum.sample_midgame_envs(book, count - len(states))]


def fit_scale(pairs):
    """Most likely SCORE_SCALE for undecided positions."""
    pairs = np.array([p for p in pairs if abs(p[0]) <= DECIDED], dtype=float)
    scales = np.arange(20, 1000, 5)
    losses = []
    for scale in scales:
        p = np.clip(1 / (1 + np.exp(-pairs[:, 0] / scale)), 1e-6, 1 - 1e-6)
        losses.append(-np.mean(pairs[:, 1] * np.log(p) + (1 - pairs[:, 1]) * np.log(1 - p)))
    print(f"best scale {scales[int(np.argmin(losses))]} from {len(pairs)} positions")
    for lo, hi in zip((-900, -300, -150, -50, -10, 11, 50, 150, 300), (-300, -150, -50, -10, 11, 50, 150, 300, 900)):
        rows = pairs[(pairs[:, 0] >= lo) & (pairs[:, 0] < hi)]
        if len(rows):
            print(f"    score {lo:5} to {hi:4}: result {rows[:, 1].mean():.1%} ({len(rows)} positions)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default=os.path.join(MODELS, 'makhos_iter_162.pt'), help='network that tells Explorer what is usual')
    ap.add_argument('--styles', nargs='+', default=[s for s in STYLES if s != 'master'], choices=list(STYLES))
    ap.add_argument('--pairs', type=int, default=50, help='starting positions per style')
    ap.add_argument('--nodes', type=int, default=20000)
    ap.add_argument('--max-drop', type=float, help='override the win chance a style may give up on one move')
    ap.add_argument('--max-margin', type=int, help='override the score a style may give up on one move')
    ap.add_argument('--min-chance', type=float, help='override the lowest win chance allowed after a style move')
    ap.add_argument('--set', nargs='*', default=[], metavar='LIMIT=VALUE', help='override any other limit, such as steer=0.2')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--calibrate', action='store_true', help='let Master play itself and fit SCORE_SCALE')
    args = ap.parse_args()

    limits = {k: v for k, v in (('max_drop', args.max_drop), ('max_margin', args.max_margin),
                                 ('min_chance', args.min_chance)) if v is not None}
    limits.update((k, float(v)) for k, v in (x.split('=') for x in args.set))
    starts = starting_positions(args.pairs, args.seed)
    with concurrent.futures.ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.model,)) as pool:
        for name in ['master'] if args.calibrate else args.styles:
            style = get_style(name, **limits)
            jobs = [(style, s, side, args.nodes, 2 * i + (side > 0))
                    for i, s in enumerate(starts) for side in (1, -1)]
            results = list(pool.map(play, jobs))
            if args.calibrate:
                fit_scale([p for r in results for p in r[3]])
                return
            scores = np.array([r[0] for r in results])
            pairs = scores.reshape(-1, 2).mean(1)  # the two games of a pair are not independent
            margin = 1.96 * pairs.std(ddof=1) / math.sqrt(len(pairs))
            print(f"{name}: +{(scores == 1).sum()} ={(scores == .5).sum()} -{(scores == 0).sum()}"
                  f" | score {scores.mean():.1%} ± {margin:.1%}")
            for who, rows in ((name, [r[1] for r in results]), ('master', [r[2] for r in results])):
                rows = np.array(rows)
                free, sac, pretty, odd, drop, depth, open_sac, open_pretty = rows.sum(0)
                n = len(rows)
                print(f"    {who:9} per game: {sac / n:.2f} sacrifices, {pretty / n:.2f} big ones"
                      f" ({open_sac / n:.2f} and {open_pretty / n:.2f} before the game is decided),"
                      f" {odd / n:.2f} unusual moves, score {drop / n:.0f} given up"
                      f" | games with a sacrifice {np.mean(rows[:, 1] > 0):.0%}, with a big one"
                      f" {np.mean(rows[:, 2] > 0):.0%} | {free / n:.1f} free moves, depth {depth / max(free, 1):.1f}",
                      flush=True)


if __name__ == '__main__':
    main()
