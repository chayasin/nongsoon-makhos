"""
Does the browser engine play exactly like the Python engine? Both use the integer network, and no endgame table.

    python engine/check.py            (needs node; about a minute)
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
from export_net import integers  # noqa: E402
from makhos.engine import alphabeta as ab, tablebase as tb  # noqa: E402
import numba as nb  # noqa: E402  after makhos: see makhos/__init__.py

W1, B1, W2, B2, W3, TABLE = (np.ascontiguousarray(p, np.int64) for p in integers())
_float = ab.evaluate


@nb.njit
def evaluate(board, weights, net):
    full, empty, pieces = 0, 0, 0
    a = B1.copy()
    for i in range(32):
        p = board[i]
        if p > 0:
            full += TABLE[0, p - 1, i]
            empty += TABLE[1, p - 1, i]
            a += W1[(p - 1) * 32 + i]
        elif p < 0:
            full -= TABLE[0, -p - 1, 31 - i]
            empty -= TABLE[1, -p - 1, 31 - i]
            a += W1[(1 - p) * 32 + i]
        pieces += p != 0
    extra = 0
    for k in range(16):
        t = B2[k]
        for j in range(len(a)):
            t += min(max(a[j], 0), 1024) * W2[k, j]
        extra += max(t, 0) * W3[k]
    return ((full * pieces + empty * (16 - pieces) + (1 << 15)) >> 16) + ((100 * extra + (1 << 31)) >> 32)


ab.evaluate = evaluate  # before the search is compiled


def answers(seed, games=9, nodes=8000):
    rng = np.random.default_rng(seed)
    engine = ab.AlphaBeta(table=np.full(int(tb.OFFSETS[-1]), tb.INVALID, np.int8))
    floats, found = ab.load_net(), []
    out, act = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    for _ in range(games):
        board = np.array([-1] * 8 + [0] * 16 + [1] * 8, np.int8)
        past = []
        for ply in range(100):
            n = tb.generate(board, out, act)
            if n == 0:
                break
            if ply % 9 == 4:
                engine.reset()
                r = engine.search(board, nodes, 60, [ab.hash_board(b) for b in past])
                found.append(dict(board=board.tolist(), past=[b.tolist() for b in past], result=[int(x) for x in r],
                                  integer=int(evaluate(board, None, None)), float=int(_float(board, engine.weights, floats))))
            past.append(board.copy())
            board = -out[rng.integers(n)][::-1].copy()
    return found


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as pool:
        cases = sum(pool.map(answers, range(4)), [])
    off = np.array([c['integer'] - c['float'] for c in cases])
    print(f"{len(cases)} positions. Integer against float evaluation: largest difference {np.abs(off).max()}, "
          f"different in {np.mean(off != 0):.1%} (100 = one man)")
    with tempfile.NamedTemporaryFile('w', suffix='.json') as f:
        json.dump(dict(nodes=8000, cases=cases), f)
        f.flush()
        sys.exit(subprocess.run(['node', os.path.join(HERE, 'check.mjs'), f.name]).returncode)
