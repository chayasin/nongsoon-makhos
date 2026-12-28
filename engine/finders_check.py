"""
Do the finders of the browser engine (src/finders.rs) answer exactly like the Python ones? (needs node)

    python engine/finders_check.py [--wasm engine.wasm] [--fake-table] [--seed 0] [--boards 3000]

find_chains needs the endgame table. With --fake-table Python uses the made-up table below; the engine must then be
built with the same one as src/table.rs (never ship that build):

    value(board): h = ((h * 31 + piece + 2) % 1000003 over the 32 squares), m = material (king 3), d = 1 + h % 20
        h % 11 == 0: 0;  h % 13 == 0: -d if m > 0 else d;  else d if m > 0 or (m == 0 and h % 3 == 0),
        -d if m < 0 or h % 3 == 1, else 0

Without it Python uses tb.load() and the engine loads engine/web/table.bin.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from makhos.engine import tablebase as tb  # noqa: E402
from makhos.play import chains, sacrifice, umbrella  # noqa: E402
from makhos.play.board import moves  # noqa: E402
import numba as nb  # noqa: E402  after makhos: see makhos/__init__.py

KINDS = ['exchange', 'sacrifice', 'combination', 'loss']
FAKE = '--fake-table' in sys.argv


@nb.njit
def fake_index(board, flip):
    h, m = 0, 0
    for i in range(32):
        p = -board[31 - i] if flip else board[i]
        h = (h * 31 + p + 2) % 1000003
        m += 1 if p == 1 else 3 if p == 2 else -1 if p == -1 else -3 if p == -2 else 0
    d = 1 + h % 20
    if h % 11 == 0:
        v = 0
    elif h % 13 == 0:
        v = -d if m > 0 else d
    elif m > 0 or (m == 0 and h % 3 == 0):
        v = d
    elif m < 0 or h % 3 == 1:
        v = -d
    else:
        v = 0
    return v + 128


if FAKE:
    tb.index_of = fake_index  # before chains._solve is compiled
_table = None


def table():
    global _table
    if _table is None:
        _table = np.arange(-128, 128).astype(np.int8) if FAKE else tb.load()
    return _table


def job(name, which, offers=0, limit=0, least=0):
    return dict(name=name, which=which, offers=offers, limit=limit, least=least)


CAP, ANALYSE, LINE, FIND, ROM, GRAND, CHAINS = range(7)
JOBS = ([job('can_capture', CAP)]
        + [job(f'analyse({o},{n})', ANALYSE, o, n) for o, n in
           ((2, 3000), (2, 500), (0, 3000), (2, 1), (2, 3), (2, 10), (2, 30), (2, 100))]
        + [job(f'forced_line({o},{n})', LINE, o, n) for o, n in ((1, 3000), (2, 7), (3, 200))]
        + [job('find', FIND), job('find_rom', ROM)]
        + [job(f'find_grand({o},{n})', GRAND, o, n) for o, n in
           ((4, 6000), (3, 1000), (4, 10), (4, 40), (4, 200), (2, 100), (0, 100), (1, 50))]
        + [job(f'chains(least={g},offers={o},limit={n})', CHAINS, o, n, g) for o, n, g in
           ((6, 200000, 2), (6, 400, 2), (6, 40, 1), (4, 4000, 1), (2, 12, 1), (0, 200, 1))])
TIMED = ['can_capture', 'analyse(2,3000)', 'analyse(2,500)', 'find', 'find_rom', 'find_grand(4,6000)',
         'find_grand(3,1000)', 'chains(least=2,offers=6,limit=200000)']


def row(*fields):
    return [1, *[int(x) for x in fields]] + [0] * (9 - len(fields))


NONE = [0] * 10


def python(j, board):
    """The answer of Python in the engine's form: 10 numbers per move; None where Python raises."""
    which, offers, limit = j['which'], j['offers'], j['limit']
    if which == CAP:
        return row() if sacrifice.can_capture(board) else NONE
    outs, _ = moves(board)

    def line_row(kind, x):
        return row(kind, x.men_given, x.kings_given, x.men_won, x.kings_won, x.deepest, x.king_down, x.wins)

    if which == LINE:
        lines = [sacrifice.forced_line(board, out, offers, limit) for out in outs]
        return sum((NONE if x is None else line_row(0, x) for x in lines), [])
    if which == ANALYSE:
        found, form = sacrifice.analyse(board, offers, limit), lambda s: line_row(KINDS.index(s.kind), s.line)
    elif which == FIND:
        found, form = umbrella.find(board), lambda t: row(t.given, t.taken, t.net, t.crowned)
    elif which == ROM:
        try:
            found = umbrella.find_rom(board)
        except IndexError:
            return None
        form = lambda t: row(t.given, t.taken, t.net)
    elif which == GRAND:
        found, form = umbrella.find_grand(board, offers, limit), lambda t: row(t.given, t.taken, t.net, t.crowned)
    else:
        found = chains.find_chains(table(), board, j['least'], offers, limit)
        form = lambda c: row(c.given)
    return sum((form(found[i]) if i in found else NONE for i in range(len(outs))), [])


def answers(part):
    index, boards = part
    return [[python(JOBS[index], np.array(b, np.int8)) for b in boards]]


def node(wasm, mode, boards, jobs):
    with tempfile.TemporaryDirectory() as tmp:
        ask, got = os.path.join(tmp, 'job.json'), os.path.join(tmp, 'answer.json')
        with open(ask, 'w') as f:
            json.dump(dict(mode=mode, table=not FAKE, boards=boards, jobs=jobs), f)
        subprocess.run(['node', os.path.join(HERE, 'finders_check.mjs'), wasm, ask, got], check=True)
        with open(got) as f:
            return json.load(f)


# ---------------------------------------------------------------- boards

def self_play(rng, count):
    """Positions at every stage of random games."""
    found = []
    while len(found) < count:
        board = np.array([-1] * 8 + [0] * 16 + [1] * 8, np.int8)
        for _ in range(150):
            outs, _ = moves(board)
            if len(outs) == 0:
                break
            found.append(board.tolist())
            board = np.ascontiguousarray(-outs[rng.integers(len(outs))][::-1])
    return [found[i] for i in rng.choice(len(found), count, replace=False)]


def scattered(rng, count, low=4, high=12, kings=None):
    """Random boards with low..high pieces, many of them kings; no man on the row where it would be a king."""
    found = []
    while len(found) < count:
        n = int(rng.integers(low, high + 1))
        squares = rng.choice(32, n, replace=False)
        mine = int(rng.integers(1, n))
        share = rng.random() * 0.8 if kings is None else kings
        b = [0] * 32
        for k, s in enumerate(squares):
            sign = 1 if k < mine else -1
            king = rng.random() < share or (s < 4 if sign > 0 else s >= 28)
            b[s] = sign * (2 if king else 1)
        found.append(b)
    return found


def choose(rng, wasm, count, seed):
    """A third self-play, a third scattered, and boards on which each finder reports something (seen by the engine;
    the counts in the report are Python's)."""
    plain = self_play(rng, count // 3) + scattered(rng, count // 3)
    pool = self_play(rng, 8000) + scattered(rng, 20000) + scattered(rng, 8000, 7, 16, 0.15)
    wanted = [('analyse(2,3000)', bit) for bit in range(4)] + [
        ('find', 0), ('find_rom', 0), ('find_grand(4,6000)', 0), ('find_grand(3,1000)', 0),
        ('chains(least=2,offers=6,limit=200000)', 0)]
    names = sorted({name for name, _ in wanted})
    masks = dict(zip(names, node(wasm, 'screen', pool, [j for name in names for j in JOBS if j['name'] == name])))
    picked = set()
    for name, bit in wanted:
        have = [i for i, m in enumerate(masks[name]) if m >> bit & 1]
        picked.update(int(i) for i in rng.choice(have, min(len(have), 160), replace=False))
    return plain + [pool[i] for i in sorted(picked)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wasm', default=os.path.join(HERE, './web/engine-simd.wasm'))
    ap.add_argument('--fake-table', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--boards', type=int, default=1200, help='before the boards picked for positive cases')
    args = ap.parse_args()
    started = time.time()
    rng = np.random.default_rng(args.seed)
    boards = choose(rng, args.wasm, args.boards, args.seed)
    print(f'{len(boards)} boards, chosen in {time.time() - started:.0f} s; table: {"made-up" if FAKE else "real"}')
    rust = node(args.wasm, 'compare', boards, JOBS)

    size = 250
    parts = [(k, boards[i:i + size]) for k in range(len(JOBS)) for i in range(0, len(boards), size)]
    ours = [[] for _ in JOBS]
    with ProcessPoolExecutor(3) as pool:
        for (k, _), part in zip(parts, pool.map(answers, parts)):
            ours[k] += part[0]

    wrong_total = 0
    print(f'{"":38}{"boards":>7}{"positive":>9}{"entries":>8}{"raised":>7}{"different":>10}')
    for j, py, rs in zip(JOBS, ours, rust):
        wrong = [i for i, (a, b) in enumerate(zip(py, rs)) if a is not None and a != b]
        positive = sum(1 for a in py if a is not None and any(a[::10]))
        entries = sum(sum(a[::10]) for a in py if a is not None)
        raised = sum(a is None for a in py)
        print(f'{j["name"]:38}{len(boards):7}{positive:9}{entries:8}{raised:7}{len(wrong):10}')
        if wrong:
            i = wrong[0]
            print('  first:', boards[i], '\n  python', py[i], '\n  engine', rs[i])
        wrong_total += len(wrong)

    named = {j['name']: a for j, a in zip(JOBS, ours)}
    for k, kind in enumerate(KINDS):
        hits = [sum(a[i] and a[i + 1] == k for i in range(0, len(a), 10)) for a in named['analyse(2,3000)']]
        print(f'kind {kind}: {sum(map(bool, hits))} boards, {sum(hits)} moves')
    for small, big in [('analyse(2,%d)' % n, 'analyse(2,3000)') for n in (1, 3, 10, 30, 100, 500)] + [
            ('find_grand(4,%d)' % n, 'find_grand(4,6000)') for n in (10, 40, 200)] + [
            ('chains(least=2,offers=6,limit=400)', 'chains(least=2,offers=6,limit=200000)')]:
        print(f'limit changes the answer: {small} against {big} on {sum(a != b for a, b in zip(named[small], named[big]))} boards')
    lines = named['forced_line(2,7)']
    print(f'forced_line(2,7) too long: {sum(a[i] == 0 for a in lines for i in range(0, len(a), 10))} moves')

    sample = self_play(np.random.default_rng(args.seed + 1), 200)
    timed = [j for j in JOBS if j['name'] in TIMED]
    for j in timed:  # compile first
        for b in sample[:20]:
            python(j, np.array(b, np.int8))
    fast = node(args.wasm, 'time', sample, timed)
    print(f'microseconds per board, {len(sample)} self-play positions: Python, engine, ratio')
    for j, us in zip(timed, fast):
        t = time.perf_counter()
        for b in sample:
            python(j, np.array(b, np.int8))
        slow = (time.perf_counter() - t) / len(sample) * 1e6
        print(f'{j["name"]:38}{slow:10.1f}{us:10.2f}{slow / us:8.0f}x')
    print(f'{"FAILED" if wrong_total else "All the same"}: {wrong_total} differences, {time.time() - started:.0f} s')
    sys.exit(bool(wrong_total))


if __name__ == '__main__':
    main()
