"""
Compare makhos/play/styles.py with the earlier makhos/measure/styles_v1.py: both play Master (from makhos/measure/styles_v1.py) from the
same starting positions, alternating game by game so that both meet the same load on the PC.

    python -m makhos.measure.styles_versions --pairs 30 --nodes 10000 --workers 1
    python -m makhos.measure.styles_versions --master-nodes 2000      # a weaker opponent
"""
import argparse
import concurrent.futures
import importlib
import json
import math
import random
import time

import numpy as np
from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import DECIDED
from makhos.engine.rules import MakhosState
from makhos.play import styles as styles_next
from makhos.measure import styles_v1 as styles
from makhos.play.board import moves, to_vector
from makhos.play import umbrella
from makhos.measure.styles import MAX_PLIES, starting_positions

VERSIONS = {  # (module, fields of Style, constants of the module)
    'old': (styles, {}, {}),
    'new': (styles_next, {}, {}),
    'none': (styles_next, {'steer': 0.0}, {}),  # no steering
}
_engine = None


def _init(engine):
    global _engine
    _engine = importlib.import_module(engine).AlphaBeta()
    for module in (styles, styles_next):
        module.choose(MakhosState(), 'trickster', _engine, 50000)


def real_starts(count, seed):
    """The normal starting position after two random moves each, close to how real games begin."""
    rng, states = random.Random(seed), []
    for _ in range(count):
        state = MakhosState()
        for _ in range(4):
            state.make_move(rng.choice(state.get_legal_moves()))
        states.append(state)
    return states


def _is(shots, state, d):
    after = to_vector(d.state.board, state.current_player)
    outs, _ = moves(to_vector(state.board, state.current_player))
    return any(np.array_equal(outs[i], after) for i in shots)


def play(job):
    version, style, state, side, nodes, master_nodes, seed, constants = job
    for name, value in constants.items():
        setattr(styles_next, name, value)
    rng = random.Random(seed)
    rows, times = [], {side: [], -side: []}
    for _ in range(MAX_PLIES):
        exact = tb.probe(_engine.table, to_vector(state.board, state.current_player))
        if exact is not None:
            winner = exact * state.current_player
            break
        over, winner = state.is_game_over()
        if over:
            break
        player = state.current_player
        here = to_vector(state.board, player)
        shots, roms = (umbrella.find(here), umbrella.find_rom(here)) if player == side else ({}, {})
        wall, cpu = time.perf_counter(), time.thread_time()
        if player == side:
            d = VERSIONS[version][0].choose(state, style, _engine, nodes, None, rng)
        else:
            d = styles.choose(state, 'master', _engine, master_nodes, None, rng)
        if d.reason != 'only move':
            times[player].append((time.perf_counter() - wall, time.thread_time() - cpu))
            if player == side:
                sac = d.sacrifice if d.sacrifice and d.sacrifice.real else None
                rows.append((d.reason, d.score, d.drop, bool(sac), bool(sac and sac.beautiful),
                             bool(shots), _is(shots, state, d), bool(roms), _is(roms, state, d)))
        state = d.state
    else:
        winner = 0
    return (winner * side + 1) / 2, rows, times[side], times[-side]


def report(name, results):
    scores = np.array([r[0] for r in results])
    pairs = scores.reshape(-1, 2).mean(1)  # the two games of a pair are not independent
    margin = 1.96 * pairs.std(ddof=1) / math.sqrt(len(pairs))
    games = len(results)
    rows = [r[1] for r in results]
    undecided = [[x for x in g if abs(x[1]) <= DECIDED] for g in rows]
    big = np.array([sum(x[4] for x in g) for g in undecided])
    shots, roms = (np.array([sum(x[k] for x in g) for g in undecided]) for k in (6, 8))
    either = np.array([sum(x[4] or x[6] or x[8] for x in g) for g in undecided])
    contested = [sum(x[4] and .1 <= styles.win_chance(x[1] + x[2]) <= .9 for x in g) for g in undecided]
    print(f"{name}: +{(scores == 1).sum()} ={(scores == .5).sum()} -{(scores == 0).sum()} | score {scores.mean():.1%} +/- {margin:.1%}"
          f" | before the result is proven, per game: {sum(x[3] for g in undecided for x in g) / games:.2f} sacrifices,"
          f" {big.mean():.2f} +/- {1.96 * big.std(ddof=1) / math.sqrt(games):.2f} big ones (win chance 10-90%: {np.mean(contested):.2f}),"
          f" games with a big one {np.mean(big > 0):.0%}, {shots.mean():.2f} +/- {1.96 * shots.std(ddof=1) / math.sqrt(games):.2f} shots,"
          f" {roms.mean():.2f} +/- {1.96 * roms.std(ddof=1) / math.sqrt(games):.2f} roms of {sum(x[7] for g in undecided for x in g) / games:.2f} turns with one"
          f" (with proven results too: {sum(x[8] for g in rows for x in g) / games:.2f} of {sum(x[7] for g in rows for x in g) / games:.2f}),"
          f" any of these {either.mean():.2f} +/- {1.96 * either.std(ddof=1) / math.sqrt(games):.2f} (games with one {np.mean(either > 0):.0%}) | steering moves {sum(x[0] == 'steering' for g in rows for x in g) / games:.2f}"
          f" | score given up {sum(x[2] for g in undecided for x in g) / games:.0f}")
    for who, k in (('style', 2), ('Master', 3)):
        wall, cpu = np.array([t for r in results for t in r[k]]).T
        print(f"    {who:6} time per free move: CPU mean {cpu.mean():.3f} s, 95% {np.quantile(cpu, .95):.3f}, most {cpu.max():.3f}"
              f" | wall mean {wall.mean():.3f}, 95% {np.quantile(wall, .95):.3f}, most {wall.max():.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--style', default='trickster', choices=list(styles.STYLES))
    ap.add_argument('--versions', nargs='+', default=['old', 'new'], choices=list(VERSIONS))
    ap.add_argument('--pairs', type=int, default=30)
    ap.add_argument('--nodes', type=int, default=10000)
    ap.add_argument('--master-nodes', type=int, help='default: the same as --nodes')
    ap.add_argument('--limits', type=json.loads, default={}, help='JSON with Style fields to change in the new version')
    ap.add_argument('--constants', type=json.loads, default={}, help='JSON with constants of styles to change')
    ap.add_argument('--real', action='store_true', help='start from the normal position after two random moves each')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--engine', default='makhos.engine.alphabeta')
    ap.add_argument('--raw', help='append the games to this file and report on all games in it; use a new seed each time')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    chosen = {v: VERSIONS[v][0].get_style(args.style, **{**VERSIONS[v][1], **(args.limits if v != 'old' else {})})
              for v in args.versions}
    starts = (real_starts if args.real else starting_positions)(args.pairs, args.seed)
    jobs = [(v, chosen[v], s, side, args.nodes, args.master_nodes or args.nodes, 100000 * args.seed + 2 * i + (side > 0), {**VERSIONS[v][2], **args.constants})
            for i, s in enumerate(starts) for side in (1, -1) for v in args.versions]
    with concurrent.futures.ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.engine,)) as pool:
        results = list(pool.map(play, jobs))
    print(f"{args.style}, {args.pairs} pairs, {args.nodes} nodes, Master {args.master_nodes or args.nodes},"
          f" {args.engine}, seed {args.seed}, {'real starts' if args.real else 'mixed starts'}, changes to new: {args.limits} {args.constants}")
    games = [(job[0], result) for job, result in zip(jobs, results)]
    if args.raw:
        with open(args.raw, 'a', encoding='utf-8') as f:
            f.writelines(json.dumps(g) + '\n' for g in games)
        with open(args.raw, encoding='utf-8') as f:
            games = [json.loads(line) for line in f]
    for v in args.versions:
        report(v, [result for version, result in games if version == v])


if __name__ == '__main__':
    main()
