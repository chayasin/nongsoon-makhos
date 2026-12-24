"""
Match two versions of the search module at equal time: the candidate against the current one.

    python scripts/match_search.py engine.alphabeta_dev engine.alphabeta --ms 20 --seconds 60
"""
import argparse
import concurrent.futures
import glob
import importlib
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine import tablebase as tb


def start_board(rng, plies):
    board = np.zeros(32, np.int8)
    board[:8], board[24:] = -1, 1
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    for _ in range(plies):
        n = tb.generate(board, out, acts)
        if n == 0:
            return None
        board = -out[rng.integers(n)][::-1].copy()
    return board


def play(board, engines, nodes, hashes, table):
    """Result for the side to move at the start: 1, 0 or -1. engines[0] moves first."""
    seen, clock = [], 0
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    depths = ([], [])
    for ply in range(200):
        side, sign = ply % 2, 1 - 2 * (ply % 2)
        if not (board > 0).any():
            return -sign, depths
        exact = tb.probe(table, board)
        if exact is not None:
            return sign * exact, depths
        key = hashes(board)
        if seen[-2::-2].count(key) >= 2 or clock >= 50:
            return 0, depths
        n = tb.generate(board, out, acts)
        if n == 0:
            return -sign, depths
        pick = 0
        if n > 1:
            action, _, depth, _ = engines[side].search(board, max_nodes=nodes[side], previous=seen)
            depths[side].append(depth)
            pick = int(np.flatnonzero(acts[:n] == action)[0])
        seen.append(key)
        new = out[pick]
        clock = 0 if ((board == 1) & (new == 0)).any() or ((board < 0) & (new == 0)).any() else clock + 1
        board = -new[::-1].copy()
    return 0, depths


def speed(engine, boards):
    spent = nodes = 0
    for b in boards:
        engine.reset()
        begun = time.perf_counter()
        nodes += engine.search(b, max_nodes=30000)[3]
        spent += time.perf_counter() - begun
    return nodes / spent


def worker(job):
    seed, names, ms, seconds, midgame = job
    pool = None
    if midgame:  # self-play positions with 8 to 11 pieces
        files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..', 'data', 'nnue', '*.npz')))
        pool = np.load(files[seed % len(files)])['boards']
        pool = pool[(np.count_nonzero(pool, axis=1) >= 8) & (np.count_nonzero(pool, axis=1) <= 11)]
    mods = [importlib.import_module(n) for n in names]
    engines, rng, table = [m.AlphaBeta() for m in mods], np.random.default_rng(seed), np.asarray(tb.load())
    boards = [b for b in (start_board(rng, p) for p in (6, 10, 14, 18)) if b is not None]
    for e in engines:
        e.search(boards[0], max_nodes=200)
    nodes = [max(200, int(np.mean([speed(e, boards) for _ in range(3)]) * ms / 1000)) for e in engines]
    scores, depths, end = [], ([], []), time.time() + seconds
    while time.time() < end:
        board = start_board(rng, int(rng.integers(4, 9))) if pool is None else pool[rng.integers(len(pool))].copy()
        if board is None:
            continue
        for new_first in (True, False):
            order = (0, 1) if new_first else (1, 0)
            for e in engines:
                e.reset()
            r, d = play(board, [engines[i] for i in order], [nodes[i] for i in order], mods[1].hash_board, table)
            for slot, i in enumerate(order):
                depths[i].extend(d[slot])
            scores.append(((r if new_first else -r) + 1) / 2)
    return scores, nodes, [float(np.mean(x)) for x in depths]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('new')
    ap.add_argument('old')
    ap.add_argument('--ms', type=float, default=20)
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--midgame', action='store_true', help='start from self-play positions with 8 to 11 pieces')
    args = ap.parse_args()
    base = int(time.time())
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        done = list(pool.map(worker, [(base + i, (args.new, args.old), args.ms, args.seconds, args.midgame) for i in range(args.workers)]))
    s = np.array(sum((d[0] for d in done), []))
    margin = 1.96 * s.reshape(-1, 2).mean(1).std(ddof=1) / math.sqrt(len(s) / 2)
    print(f"{args.new} vs {args.old} at {args.ms:g} ms: +{(s == 1).sum()} ={(s == .5).sum()} -{(s == 0).sum()} "
          f"| score {s.mean():.1%} ± {margin:.1%}")
    print("nodes per move", np.mean([d[1] for d in done], 0).astype(int), "| mean depth", np.mean([d[2] for d in done], 0).round(1))
