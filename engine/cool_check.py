"""
Is src/cool.rs the same as makhos/play/cool.py? Both use the integer network, as in check.py.

    python engine/cool_check.py                        (needs node and ./engine/build.sh; about a minute)
    python engine/cool_check.py simd.wasm plain.wasm   (other builds)
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
from check import evaluate  # noqa: E402  replaces ab.evaluate by the integer one
from makhos.engine import alphabeta as ab, tablebase as tb  # noqa: E402
from makhos.play import cool  # noqa: E402
import numba as nb  # noqa: E402  after makhos: see makhos/__init__.py

cool.evaluate = evaluate  # before the search is compiled
ENGINE = SimpleNamespace(weights=np.zeros((2, 2, 32), np.float32), net=ab.empty_net())  # the integer evaluation reads neither
OUT, ACT = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
EXACT = 1e-9


def moves(board):
    n = tb.generate(board, OUT, ACT)
    return OUT[:n].copy()


def self_play(rng, games):
    found = []
    for _ in range(games):
        board = np.array([-1] * 8 + [0] * 16 + [1] * 8, np.int8)
        for _ in range(100):
            out = moves(board)
            if not len(out):
                break
            found.append(board.copy())
            board = -out[rng.integers(len(out))][::-1].copy()
    return found


def scattered(rng, count, low, high, kings):
    """Random boards of low..high pieces; kings: the share of the pieces that are kings"""
    found = []
    while len(found) < count:
        board = np.zeros(32, np.int8)
        pieces = int(rng.integers(low, high + 1))
        mine = int(rng.integers(max(1, pieces // 2 - 2), min(pieces - 1, pieces // 2 + 2) + 1))
        for k in range(pieces):
            side = 1 if k < mine else -1
            king = rng.random() < kings
            allowed = np.arange(32) if king else np.arange(4, 32) if side > 0 else np.arange(28)
            board[rng.choice(allowed[board[allowed] == 0])] = side * (2 if king else 1)
        found.append(board)
    return found


def over_limit(board):
    """Lines of this board that cool._tricks dropped for looking at more than LIMIT positions"""
    out = moves(board)
    theirs, start = cool._count(board)
    if len(out) < 2 or cool._count(out[0])[0] < theirs:
        return 0
    over, left, child = 0, np.zeros(1, np.int64), np.empty(32, np.int8)
    floor = evaluate(board, None, None) - cool.SLACK
    for after in out:
        cool._turn(after, child)
        if cool._must_take(child, 1, cool._outs, cool._acts):
            left[0] = cool.LIMIT
            promoted = cool.KING_VALUE - 1 if cool._crowned(board, after) else 0
            cool._line(child, False, start + promoted, 0, 0, -1, False, cool.OFFERS - 1, 1, cool._outs, cool._acts, left, floor,
                       ENGINE.weights, ENGINE.net)
            over += left[0] < 0
    return over


@nb.njit
def argsort(scores):
    return np.argsort(-scores)


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, 1000 * (time.perf_counter() - start)


def cases():
    rng = np.random.default_rng(1)
    boards = self_play(rng, 45) + scattered(rng, 2000, 6, 14, 0.25) + scattered(rng, 500, 6, 14, 0.6) + scattered(rng, 100, 15, 24, 0.5)
    cool.tricks(ENGINE, boards[0])  # compile
    tricks = [timed(cool.tricks, ENGINE, b) for b in boards]
    over = [over_limit(b) for b in boards]

    some = [i for i, (found, _) in enumerate(tricks) if found.any() and np.count_nonzero(boards[i]) > 5]
    large = [i for i, b in enumerate(boards) if np.count_nonzero(b) > 5 and len(moves(b))]
    chosen = list(rng.choice(some, min(150, len(some)), replace=False)) + list(rng.choice(large, 250, replace=False))
    cool.expected(ENGINE, moves(boards[chosen[0]]), 3)  # compile
    expected = []
    for turns, which in ((3, chosen), (1, chosen[::4]), (2, chosen[1::4]), (4, chosen[2::8]), (0, chosen[3::40])):
        for i in which:
            outs = moves(boards[i])
            value, ms = timed(cool.expected, ENGINE, outs, turns)
            expected.append(dict(outs=outs.tolist(), turns=turns, python=value.tolist(), ms=ms))

    # equal scores are where an unstable sort shows: few different values, every length
    sorts = [rng.integers(-v, v + 1, n).astype(np.int8) for n in list(range(65)) + [100, 128, 200, 255, 256] for v in (0, 1, 3, 100)
             for _ in range(3)]
    # every input of exp() in the search is k / 25 for a whole k <= 0
    exps = [-k / cool.NATURAL for k in range(40001)]
    return dict(tricks=[dict(board=b.tolist(), python=f.tolist(), ms=ms) for b, (f, ms) in zip(boards, tricks)],
                expected=expected,
                sorts=[dict(scores=s.tolist(), python=argsort(s.astype(np.float64)).tolist()) for s in sorts],
                exps=exps), over


def compare(name, python, wasm):
    """Returns (numbers, numbers not bit for bit the same, largest difference, lists of another length)"""
    numbers = unequal = lengths = 0
    largest = 0.0
    for a, b in zip(python, wasm):
        if len(a) != len(b):
            lengths += 1
            continue
        for x, y in zip(a, b):
            numbers += 1
            unequal += x != y
            largest = max(largest, abs(x - y))
    print(f"  {name}: {len(python)} calls, {numbers} numbers, {unequal} not identical, largest difference {largest:.3g}, "
          f"{lengths} of another length")
    return lengths == 0 and len(python) == len(wasm) and largest <= EXACT


def times(ms):
    return f"median {np.median(ms):.3f} ms, worst {np.max(ms):.1f} ms"


if __name__ == '__main__':
    builds = sys.argv[1:] or [os.path.join(HERE, 'web', f) for f in ('engine-simd.wasm', 'engine.wasm')]
    data, over = cases()
    found = [np.array(c['python']) for c in data['tricks']]
    print(f"{len(found)} boards; {sum(f.any() for f in found)} with a trick, {sum((f >= 7).any() for f in found)} with beauty 7 or more, "
          f"largest {max(f.max(initial=0) for f in found):g}; {sum(o > 0 for o in over)} boards ({sum(over)} moves) reach LIMIT")
    by_turns = {t: [c for c in data['expected'] if c['turns'] == t] for t in (3, 1, 2, 4, 0)}
    print('expected(), boards per turns:', {t: len(c) for t, c in by_turns.items()},
          '; moves:', sum(len(c['outs']) for c in data['expected']),
          '; not zero:', sum(v != 0 for c in data['expected'] for v in c['python']))
    print(f"Python tricks(): {times([c['ms'] for c in data['tricks']])}")
    for t, c in by_turns.items():
        print(f"Python expected(turns={t}): {times([x['ms'] for x in c])}")

    good = True
    with tempfile.NamedTemporaryFile('w', suffix='.json') as f:
        json.dump(data, f)
        f.flush()
        run = [subprocess.Popen(['node', os.path.join(HERE, 'cool_check.mjs'), f.name, b], stdout=subprocess.PIPE) for b in builds]
        answers = [json.loads(p.communicate()[0]) for p in run]
        assert all(p.returncode == 0 for p in run)
    for build, a in zip(builds, answers):
        print(build)
        good &= compare('tricks()', [c['python'] for c in data['tricks']], a['tricks'])
        good &= compare('expected()', [c['python'] for c in data['expected']], a['expected'])
        good &= compare('argsort', [c['python'] for c in data['sorts']], a['sorts'])
        good &= compare('exp(k/25)', [[math.exp(x) for x in data['exps']]], [a['exps']])
        print(f"  tricks(): {times(a['tricks_ms'])}")
        for t, c in by_turns.items():
            print(f"  expected(turns={t}): {times([ms for x, ms in zip(data['expected'], a['expected_ms']) if x['turns'] == t])}")
    print('the same' if good else 'DIFFERENT')
    sys.exit(0 if good else 1)
