"""
Backward from good sacrifices: boards from which a sound ทิ้งร่ม, shot or big sacrifice can be reached.

    python -m train.backward --minutes 8 --workers 3

1. Find self-play positions in which such a sacrifice is the best move of a search.
2. Take moves back, one side after the other, and keep only boards from which the rules really allow the way there.
3. The boards become starting positions for self-play games (train.nnue data --starts), so each gets an honest score and
   result: the opponent may well have a better move than walking into it.
"""
import argparse
import concurrent.futures
import glob
import os
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
STARTS = os.path.join(ROOT, 'data', 'backward_starts.npz')
BACK = 6  # half-moves taken back at most


def row_col(i):
    return i // 4, i % 4 * 2 + (i // 4 % 2 == 0)


def earlier(board, rng):
    """
    A random board one quiet half-move earlier, seen by the side that then was to move, or None.
    board is seen by the side to move now, so the move taken back is the other side's.
    """
    from play.board import moves
    b = -board[::-1]  # seen by the side that has just moved: its pieces are positive and its men move up
    options = []
    for i in np.flatnonzero(b > 0):
        r, c = row_col(i)
        for dr, dc in ((1, -1), (1, 1), (-1, -1), (-1, 1)):
            if b[i] == 1 and dr < 0:
                continue
            for step in range(1, 8 if b[i] == 2 else 2):
                nr, nc = r + dr * step, c + dc * step
                if not (0 <= nr < 8 and 0 <= nc < 8) or b[nr * 4 + nc // 2] != 0:
                    break
                options.append((i, nr * 4 + nc // 2, b[i]))
        if b[i] == 2 and r == 0:  # it may have become a king with this move
            options += [(i, 4 + nc // 2, 1) for nc in (c - 1, c + 1) if 0 <= nc < 8 and b[4 + nc // 2] == 0]
    for k in rng.permutation(len(options)):
        i, j, piece = options[k]
        before = b.copy()
        before[i], before[j] = 0, piece
        outs, _ = moves(before)
        if any((out == b).all() for out in outs):  # legal: also rules out boards with a forced capture
            return before
    return None


def work(job):
    seed, seconds = job
    from engine.alphabeta import DECIDED, AlphaBeta
    from play.board import moves
    from play.sacrifice import analyse
    from play.umbrella import find, find_rom
    rng, engine, end = np.random.default_rng(seed), AlphaBeta(), time.time() + seconds
    files = sorted(glob.glob(os.path.join(ROOT, 'data', 'nnue', '*.npz')))
    boards, starts, kinds, back, seeds = np.load(files[rng.integers(len(files))])['boards'], [], [], [], [0, 0, 0]
    while time.time() < end:
        board = boards[rng.integers(len(boards))]
        if np.count_nonzero(board) < 6:
            continue
        rom, shot = find_rom(board), find(board)
        wanted = {**{i: 2 for i, s in (analyse(board).items() if rng.random() < 0.2 else ()) if s.beautiful},
                  **{i: 1 for i in shot}, **{i: 0 for i in rom}}
        if not wanted:
            continue
        engine.reset()
        action, score, _, _ = engine.search(board, max_nodes=20000)
        best = np.flatnonzero(moves(board)[1] == action)
        if len(best) != 1 or best[0] not in wanted or score < 30:
            continue
        kind = wanted[int(best[0])]
        seeds[kind] += 1
        for _ in range(6 if kind == 0 else 3):  # several ways back; more for a real ทิ้งร่ม, which is rare
            now = board
            for n in range(1, BACK + 1):
                now = earlier(now, rng)
                if now is None:
                    break
                if n >= 2:
                    starts.append(now); kinds.append(kind); back.append(n)
    return np.array(starts, np.int8).reshape(-1, 32), np.array(kinds, np.int8), np.array(back, np.int8), seeds


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=8)
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(work, [(int(time.time()) + i, args.minutes * 60) for i in range(args.workers)]))
    boards, kinds, back = (np.concatenate([p[k] for p in parts]) for k in range(3))
    boards, first = np.unique(boards, axis=0, return_index=True)
    print('sound sacrifices found (ทิ้งร่ม, shot, big):', np.sum([p[3] for p in parts], 0).tolist())
    print(f"{len(boards):,} different boards 2 to {BACK} half-moves earlier; by kind {np.bincount(kinds[first], minlength=3).tolist()}")
    np.savez_compressed(STARTS, boards=boards, kinds=kinds[first], back=back[first])
