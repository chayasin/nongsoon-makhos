"""
Exact endgame tables one layer at a time: every position with 6 pieces, from the finished table of 2 to 5 pieces.
The 5-piece table (makhos/engine/tablebase.py) and the search are not touched.

A layer is split by material. A class (a, b, c, d) is my men, my kings, their men, their kings, seen from the side to
move; (a, b, c, d) and (c, d, a, b) need each other and are solved together. A promotion leads to a class with one man
less, so classes with fewer men come first. Captures lead to the table below.

Inside a class a man never goes back. Each placing of the men is a small problem of its own (a slice), in which only
kings move; slices whose men have fewer steps left to go come first. A slice is solved backwards from its decided
positions, in order of distance, so nothing is scanned twice and no distance is ever cut off.

Files: one per class, <pieces>_<a>_<b>_<c>_<d>.npy, in the order of locate(). Wins always take an odd number of plies
and losses an even number, so half the distance is stored:
    0        draw
    v > 0    side to move wins in 2v-1 plies
    v < 0    side to move loses in 2(-v-1) plies (-1 = already lost)
    largest  impossible: two men on one square
int8 is used up to 250 plies. A class with a longer win is written as int16, so a long win never turns into a draw.

Like the smaller table this ignores the 50-ply and repetition rules: a stored draw or loss cannot become a win under
them, but a stored win of more than 50 plies may be stopped by them.

Build with: python -m makhos.engine.tablebase6 --threads 10
Finished classes are kept, so the same command goes on after an interruption.
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from math import comb

import numba as nb
import numpy as np
from numba.cpython.unsafe.numbers import trailing_zeros

from makhos.engine import tablebase as tb
from makhos.engine.small_table import has_capture
from makhos.paths import DATA

PATH = os.path.join(DATA, 'table6')
IMPOSSIBLE = 32767  # in memory: plies as in tablebase.py, but int16
LEVELS = 8192       # longest distance the solver can handle; it stops with an error beyond that
DECIDED, NO_LOSS = 254, 255  # in `left`: result fixed by a capture; a draw or win is certain, so never lost

BINOM = np.array([[comb(n, k) for k in range(7)] for n in range(33)], dtype=np.int64)
STEP = np.full((32, 4), -1, np.int64)  # next square in each direction
for _s in range(32):
    for _d in range(4):
        STEP[_s, _d] = tb._sq.py_func(_s // 4 + tb.DR[_d], tb._col.py_func(_s) + tb.DC[_d])


# ---------------------------------------------------------------- order of the positions

@nb.njit(cache=True, nogil=True)
def class_size(a, b, c, d):
    n = 32 - a - c
    return BINOM[28, a] * BINOM[28, c] * BINOM[n, b] * BINOM[n - b, d]


@nb.njit(cache=True, nogil=True)
def locate(board, flip):
    """Place of a board in the file of its class; flip: of the opponent's view of it. Works for legal boards."""
    a = b = c = d = 0
    men = their_men = kings = their_kings = free = 0
    for i in range(32):
        p = -board[31 - i] if flip else board[i]
        if p == 1:
            a += 1
            men += BINOM[i - 4, a]
        elif p == -1:
            c += 1
            their_men += BINOM[i, c]
        else:
            if p == 2:
                b += 1
                kings += BINOM[free, b]
            elif p == -2:
                d += 1
                their_kings += BINOM[free - b, d]
            free += 1
    n = 32 - a - c
    return ((men * BINOM[28, c] + their_men) * BINOM[n, b] + kings) * BINOM[n - b, d] + their_kings


@nb.njit(cache=True, nogil=True)
def _subset(rank, k):
    """The k-element set of numbers with this rank, as bits."""
    bits, x = 0, 32
    while k:
        x -= 1
        if BINOM[x, k] <= rank:
            rank -= BINOM[x, k]
            bits |= 1 << x
            k -= 1
    return bits


@nb.njit(cache=True, nogil=True)
def unlocate(a, b, c, d, index, board):
    """Inverse of locate; False if two men share a square."""
    n = 32 - a - c
    index, their_kings = index // BINOM[n - b, d], index % BINOM[n - b, d]
    index, kings = index // BINOM[n, b], index % BINOM[n, b]
    men, theirs = _subset(index // BINOM[28, c], a) << 4, _subset(index % BINOM[28, c], c)
    if men & theirs:
        return False
    kings, their_kings = _subset(kings, b), _subset(their_kings, d)
    free = other = 0
    for i in range(32):
        board[i] = 0
        if men >> i & 1:
            board[i] = 1
        elif theirs >> i & 1:
            board[i] = -1
        else:
            if kings >> free & 1:
                board[i] = 2
            else:
                if their_kings >> other & 1:
                    board[i] = -2
                other += 1
            free += 1
    return True


# ---------------------------------------------------------------- one slice

@nb.njit(cache=True, nogil=True)
def _rank_kings(first, second, place, ways):
    """Order of the kings on the squares without men. place: number of such squares before each square."""
    r = q = i = 0
    m = first
    while m:
        s = trailing_zeros(m)
        m &= m - 1
        i += 1
        r += BINOM[place[s], i]
    i = 0
    m = second
    while m:
        s = trailing_zeros(m)
        m &= m - 1
        i += 1
        before = first & ((1 << s) - 1)
        x = place[s]
        while before:
            before &= before - 1
            x -= 1
        q += BINOM[x, i]
    return r * ways + q


@nb.njit(cache=True, nogil=True)
def _flip(m):
    out = 0
    while m:
        out |= 1 << (31 - trailing_zeros(m))
        m &= m - 1
    return out


@nb.njit(cache=True, nogil=True)
def _king_steps(kings, taken):
    """Number of quiet king moves."""
    count = 0
    while kings:
        s = trailing_zeros(kings)
        kings &= kings - 1
        for d in range(4):
            t = STEP[s, d]
            while t >= 0 and not taken >> t & 1:
                count += 1
                t = STEP[t, d]
    return count


@nb.njit(cache=True, nogil=True)
def _outside(board, below, same, promoted, out, acts):
    """
    Results of all moves that leave the slice: captures, or men's moves if there is no capture.
    Returns (quickest win or 0, longest loss or 0, a draw exists, decided by a capture).
    """
    win, loss, draw = LEVELS, 0, False
    capture = has_capture(board)
    if capture:
        n = tb.generate(board, out, acts)
        for i in range(n):
            v = int(tb.child_value(below, out[i]))
            if v < 0:
                win = min(win, -v)
            elif v == 0:
                draw = True
            else:
                loss = max(loss, v)
    else:
        for s in range(4, 32):
            if board[s] != 1:
                continue
            for d in range(2):
                t = STEP[s, d]
                if t < 0 or board[t] != 0:
                    continue
                board[s] = 0
                board[t] = 2 if t < 4 else 1
                v = int(promoted[locate(board, True)] if t < 4 else same[locate(board, True)])
                board[s], board[t] = 1, 0
                if v < 0:
                    win = min(win, -v)
                elif v == 0:
                    draw = True
                else:
                    loss = max(loss, v)
    return (win if win < LEVELS else 0), loss, draw, capture


@nb.njit(cache=True, nogil=True)
def solve_slices(slices, a, b, c, d, below, white, black, white_promoted, black_promoted):
    """
    Solve these placings of the men (first side "white", second "black"), both sides to move.
    white, black: the classes (a, b, c, d) and (c, d, a, b), filled in here. *_promoted: where a promotion leads.
    Returns the longest distance.
    """
    n = 32 - a - c
    ways_w, ways_b = BINOM[n, b], BINOM[n - b, d]      # white to move
    size, ways_flipped = ways_w * ways_b, BINOM[n - d, b]
    value = np.empty(2 * size, np.int16)   # 0: not decided yet
    left = np.empty(2 * size, np.uint8)    # king moves not yet known to lose
    worst = np.empty(2 * size, np.int16)   # longest loss among the moves that leave the slice
    later = np.empty(2 * size, np.int32)   # linked lists of positions that are due at a later distance
    queue = np.empty(2 * size, np.int32)
    due = np.full(LEVELS + 2, -1, np.int32)
    kings = np.empty((size, 2), np.int64)
    board, acts = np.empty(32, np.int8), np.empty(tb.MAX_MOVES, np.int64)
    out = np.empty((tb.MAX_MOVES, 32), np.int8)
    place, place_flipped = np.empty(32, np.int64), np.empty(32, np.int64)
    free, free2 = np.empty(32, np.int64), np.empty(32, np.int64)
    # subsets in order of rank are simply the numbers with k bits, in order
    sets_w, sets_b = np.empty(ways_w, np.int64), np.empty(ways_b, np.int64)
    for i in range(ways_w):
        sets_w[i] = _subset(i, b)
    for i in range(ways_b):
        sets_b[i] = _subset(i, d)
    longest = 0

    for number in slices:
        men = (_subset(number // BINOM[28, c], a) << 4, _subset(number % BINOM[28, c], c))
        all_men = men[0] | men[1]
        count = 0
        for s in range(32):
            place[s] = count
            if not all_men >> s & 1:
                free[count] = s
                count += 1
        for s in range(32):
            place_flipped[31 - s] = n - place[s] - (0 if all_men >> s & 1 else 1)

        # 1. what the moves out of the slice are worth
        due[:] = -1
        waiting = 0
        for i in range(ways_w):
            w, other = 0, 0
            for x in range(n):
                if sets_w[i] >> x & 1:
                    w |= 1 << free[x]
                else:
                    free2[other] = free[x]
                    other += 1
            for j in range(ways_b):
                k, m = 0, sets_b[j]
                while m:
                    k |= 1 << free2[trailing_zeros(m)]
                    m &= m - 1
                at = i * ways_b + j
                kings[at, 0], kings[at, 1] = w, k
                taken = all_men | w | k
                for side in range(2):
                    for s in range(32):
                        bit = 1 << (31 - s if side else s)
                        p = 0
                        if taken & bit:
                            p = 1 if men[0] & bit else 2 if w & bit else -1 if men[1] & bit else -2
                        board[s] = -p if side else p
                    win, loss, draw, capture = _outside(board, below, white if side else black,
                                                        black_promoted if side else white_promoted, out, acts)
                    x = side * size + at
                    value[x], worst[x] = 0, loss
                    steps = 0 if capture else _king_steps(k if side else w, taken)
                    when = -1
                    if win:
                        when = win
                    elif not draw and steps == 0:
                        when = loss + 1 if loss else 0  # no move at all is a loss
                    if when >= 0:
                        later[x], due[when] = due[when], x
                        waiting += 1
                    left[x] = DECIDED if capture else NO_LOSS if win or draw else steps

        # 2. backwards through the king moves, nearest decisions first
        head = tail = level = 0
        while head < tail or waiting:
            if level >= LEVELS:
                raise ValueError('a win is longer than LEVELS')
            x = due[level]
            while x >= 0:
                waiting -= 1
                if value[x] == 0:
                    value[x] = level if level % 2 else -(level + 1)
                    queue[tail] = x
                    tail += 1
                x = later[x]
            end = tail
            if end > head:
                longest = max(longest, level)
            while head < end:
                x = queue[head]
                head += 1
                side, at = x // size, x % size
                w, k = kings[at, 0], kings[at, 1]
                taken = all_men | w | k
                mover = 1 - side  # who made the last move; the slides are the same backwards
                m = k if mover else w
                while m:
                    s = trailing_zeros(m)
                    m &= m - 1
                    for dr in range(4):
                        t = STEP[s, dr]
                        while t >= 0 and not taken >> t & 1:
                            change = 1 << s | 1 << t
                            t = STEP[t, dr]
                            if mover:
                                y = size + _rank_kings(w, k ^ change, place, ways_b)
                            else:
                                y = _rank_kings(w ^ change, k, place, ways_b)
                            if value[y] != 0 or left[y] == DECIDED:
                                continue
                            if level % 2 == 0:  # x is lost, so moving there wins
                                value[y] = level + 1
                                queue[tail] = y
                                tail += 1
                            elif left[y] != NO_LOSS:
                                left[y] -= 1
                                if left[y] == 0:
                                    when = max(level, worst[y]) + 1
                                    if when == level + 1:
                                        value[y] = -(when + 1)
                                        queue[tail] = y
                                        tail += 1
                                    else:
                                        later[y], due[when] = due[when], y
                                        waiting += 1
            level += 1

        # 3. store both views
        flipped = _partner(number, a, c)
        for at in range(size):
            white[number * size + at] = value[at]
            y = _rank_kings(_flip(kings[at, 1]), _flip(kings[at, 0]), place_flipped, ways_flipped)
            black[flipped * size + y] = value[size + at]
    return longest


@nb.njit(cache=True, nogil=True)
def _partner(number, a, c):
    """The same placing of the men seen by the other side."""
    men, theirs = _subset(number // BINOM[28, c], a) << 4, _subset(number % BINOM[28, c], c)
    r = q = i = 0
    m = _flip(theirs)
    while m:
        i += 1
        r += BINOM[trailing_zeros(m) - 4, i]
        m &= m - 1
    i, m = 0, _flip(men)
    while m:
        i += 1
        q += BINOM[trailing_zeros(m), i]
        m &= m - 1
    return r * BINOM[28, a] + q


@nb.njit(cache=True, nogil=True)
def _steps_to_go(a, c, same):
    """Rows the men still have to go, for every placing; -1: impossible, or (in a class that is its own partner) done
    together with its partner."""
    out = np.empty(BINOM[28, a] * BINOM[28, c], np.int16)
    for number in range(len(out)):
        men, theirs = _subset(number // BINOM[28, c], a) << 4, _subset(number % BINOM[28, c], c)
        if men & theirs or (same and _partner(number, a, c) < number):
            out[number] = -1
            continue
        total = 0
        for s in range(32):
            total += (men >> s & 1) * (s // 4) + (theirs >> s & 1) * (7 - s // 4)
        out[number] = total
    return out


# ---------------------------------------------------------------- files

def pairs(pieces):
    """Material classes in the order in which they can be solved, one of each pair."""
    sides = [(a, b) for a in range(pieces) for b in range(pieces) if a + b]
    found = [x + y for x in sides for y in sides if sum(x + y) == pieces and x >= y]
    return sorted(found, key=lambda m: (m[0] + m[2], m))


def file_of(folder, material):
    return os.path.join(folder, '_'.join(map(str, (sum(material),) + tuple(material))) + '.npy')


@nb.njit(cache=True, nogil=True)
def _halve(x, out, impossible):
    for i in range(len(x)):
        v = int(x[i])
        out[i] = impossible if v == IMPOSSIBLE else (v + 1) // 2 if v > 0 else -((1 - v) // 2) if v < 0 else 0


@nb.njit(cache=True, nogil=True)
def _double(x, out, impossible):
    for i in range(len(x)):
        v = int(x[i])
        out[i] = IMPOSSIBLE if v == impossible else 2 * v - 1 if v > 0 else 2 * v + 1 if v < 0 else 0


def pack(x, longest):
    """In-memory distances -> half distances, int8 where they fit."""
    small = longest <= 250
    out = np.empty(len(x), np.int8 if small else np.int16)
    _halve(x, out, 127 if small else IMPOSSIBLE)
    return out


def unpack(stored):
    out = np.empty(len(stored), np.int16)
    _double(stored, out, 127 if stored.dtype == np.int8 else IMPOSSIBLE)
    return out


def read(folder, material):
    """Distances of a class, as in tablebase.py but int16 and in the order of locate()."""
    return unpack(np.load(file_of(folder, material)))


def _save(path, data):
    with open(path + '.tmp', 'wb') as f:
        np.save(f, data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + '.tmp', path)


@nb.njit(cache=True, nogil=True)
def _count(x, wins):
    """Counts wins by distance; returns (legal, draws, losses)."""
    legal = draws = losses = 0
    for v in x:
        if v == IMPOSSIBLE:
            continue
        legal += 1
        if v > 0:
            wins[v] += 1
        elif v < 0:
            losses += 1
        else:
            draws += 1
    return legal, draws, losses


# ---------------------------------------------------------------- build

def _promoted(folder, a, b, c, d):
    """Where a promotion by the first side leads: seen by the other side."""
    return read(folder, (c, d, a - 1, b + 1)) if a else np.zeros(0, np.int16)


def solve(folder, material, below, threads, pool):
    """One pair of classes in memory: (first, second, longest distance)."""
    a, b, c, d = material
    other = (c, d, a, b)
    first = np.full(class_size(*material), IMPOSSIBLE, np.int16)
    second = first if other == material else np.full(class_size(*other), IMPOSSIBLE, np.int16)
    promoted = _promoted(folder, a, b, c, d), _promoted(folder, c, d, a, b)
    steps = _steps_to_go(a, c, other == material)
    order = np.argsort(steps, kind='stable')
    size = len(first) // len(steps)
    longest = 0
    at = np.searchsorted(steps[order], np.arange(steps.max() + 2))
    for lo, hi in zip(at[:-1], at[1:]):
        # small enough to share the work evenly, large enough to make starting it cheap
        chunk = max(1, min(-(-(hi - lo) // threads), 100_000 // size))
        jobs = [pool.submit(solve_slices, order[i:min(i + chunk, hi)], a, b, c, d, below, first, second, *promoted)
                for i in range(lo, hi, chunk)]
        longest = max([longest] + [job.result() for job in jobs])
    return first, second, longest


def build(folder=PATH, pieces=6, below=None, threads=10, only=None):
    """
    Solve and save every pair of classes that is not finished yet. below: table of all smaller positions.
    only: list of materials to restrict it to (what they depend on must exist).
    """
    if below is None:
        below = np.load(tb.TABLE_PATH)
    if len(below) < tb.OFFSETS[pieces]:
        raise ValueError(f'the table below must cover {pieces - 1} pieces')
    below = np.ascontiguousarray(below)
    os.makedirs(folder, exist_ok=True)
    todo = [m for m in pairs(pieces) if only is None or m in only]
    total, done, spent, solved = sum(2 * class_size(*m) for m in todo), 0, 0.0, 0
    with ThreadPoolExecutor(threads) as pool:
        for number, m in enumerate(todo, 1):
            other, report = m[2:] + m[:2], file_of(folder, m)[:-4] + '.json'
            if os.path.exists(report):  # written last
                done += 2 * class_size(*m)
                continue
            start = time.time()
            first, second, longest = solve(folder, m, below, threads, pool)
            _save(file_of(folder, m), pack(first, longest))
            if other != m:
                _save(file_of(folder, other), pack(second, longest))
            wins, counts = np.zeros(LEVELS + 1, np.int64), np.zeros(3, np.int64)
            for x in (first,) if other == m else (first, second):
                counts += _count(x, wins)
            seconds = time.time() - start
            info = dict(material=m, legal=int(counts[0]), draws=int(counts[1]), losses=int(counts[2]),
                        wins=int(wins.sum()), longest=int(longest), wins_over_50=int(wins[51:].sum()),
                        wins_over_125=int(wins[126:].sum()), seconds=round(seconds, 1), threads=threads,
                        wins_by_plies={int(k): int(wins[k]) for k in np.flatnonzero(wins)})
            with open(report + '.tmp', 'w') as f:
                json.dump(info, f)
            os.replace(report + '.tmp', report)
            done, spent, solved = done + 2 * class_size(*m), spent + seconds, solved + 2 * class_size(*m)
            legal = max(info['legal'], 1)
            print(f"{number}/{len(todo)} {m}: {info['legal']:,} positions | win {info['wins'] / legal:.1%} "
                  f"draw {info['draws'] / legal:.1%} loss {info['losses'] / legal:.1%} | longest {longest} plies | "
                  f"{seconds:.0f}s | {done / total:.0%}, about {(total - done) * spent / solved / 60:.0f} min left",
                  flush=True)


# ---------------------------------------------------------------- check

@nb.njit(cache=True, nogil=True)
def count_wrong(indices, a, b, c, d, own, below, same, promoted):
    """
    Compares positions with their successors, found by the move generator of the engine: (legal, wrong).
    own: the class itself; same: its partner; promoted: where a promotion leads.
    If every entry of a layer passes, and the table below is right, the layer is right: distances only ever go down.
    """
    board, acts = np.empty(32, np.int8), np.empty(tb.MAX_MOVES, np.int64)
    out = np.empty((tb.MAX_MOVES, 32), np.int8)
    legal = wrong = 0
    pieces = a + b + c + d
    for index in indices:
        if not unlocate(a, b, c, d, index, board):
            wrong += own[index] != IMPOSSIBLE
            continue
        legal += 1
        win, loss, draw = LEVELS, -1, False
        for i in range(tb.generate(board, out, acts)):
            men = kept = 0
            for s in range(32):
                men += out[i, s] == 1
                kept += out[i, s] != 0
            if kept < pieces:
                v = int(tb.child_value(below, out[i]))
            elif men < a:
                v = int(promoted[locate(out[i], True)])
            else:
                v = int(same[locate(out[i], True)])
            if v < 0:
                win = min(win, -v)
            elif v == 0:
                draw = True
            else:
                loss = max(loss, v)
        expected = win if win < LEVELS else 0 if draw else -(loss + 2)
        wrong += own[index] != expected
    return legal, wrong


def check(folder, material, below, threads, sample=None, seed=0):
    """count_wrong for a whole class, or for `sample` random entries of it."""
    a, b, c, d = material
    own, same, promoted = read(folder, material), read(folder, (c, d, a, b)), _promoted(folder, a, b, c, d)
    n = len(own)
    if sample is None or sample >= n:
        parts = [np.arange(i, min(i + 200_000, n)) for i in range(0, n, 200_000)]
    else:
        parts = np.array_split(np.random.default_rng(seed).integers(0, n, sample), 4 * threads)
    with ThreadPoolExecutor(threads) as pool:
        found = list(pool.map(lambda x: count_wrong(x, a, b, c, d, own, below, same, promoted), parts))
    return tuple(int(v) for v in np.sum(found, axis=0))


@nb.njit(cache=True, nogil=True)
def count_different(own, a, b, c, d, table, lo, hi):
    """Compares a class of at most 5 pieces with the table of tablebase.py: (legal, different)."""
    board = np.empty(32, np.int8)
    legal = different = 0
    for index in range(lo, hi):
        if unlocate(a, b, c, d, index, board):
            legal += 1
            different += int(own[index]) != int(table[tb.index_of(board, False)])
        else:
            different += own[index] != IMPOSSIBLE
    return legal, different


def compare(folder, pieces, table, threads, only=None):
    """Compares a whole layer of at most 5 pieces with the table of tablebase.py: (legal, different)."""
    total = np.zeros(2, np.int64)
    with ThreadPoolExecutor(threads) as pool:
        for m in pairs(pieces) if only is None else only:
            for x in {m, m[2:] + m[:2]}:
                own = read(folder, x)
                cuts = np.linspace(0, len(own), 8 * threads + 1).astype(np.int64)
                total += np.sum(list(pool.map(lambda i: count_different(own, *x, table, cuts[i], cuts[i + 1]),
                                              range(len(cuts) - 1))), axis=0)
    return int(total[0]), int(total[1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build the 6-piece endgame table, or check a finished one.')
    parser.add_argument('--threads', type=int, default=10)
    parser.add_argument('--out', default=PATH)
    parser.add_argument('--pieces', type=int, default=6, choices=range(2, 7), help='fewer than 6 only as a test')
    parser.add_argument('--only', nargs='*', help='materials such as 1_0_0_5; default: all')
    parser.add_argument('--check', type=int, metavar='N', help='check N random entries per class (0: all) instead')
    args = parser.parse_args()
    only = args.only and [tuple(map(int, x.split('_'))) for x in args.only]
    if unknown := set(only or []) - set(pairs(args.pieces)):
        parser.error(f'not one of the classes: {unknown}; choose from {pairs(args.pieces)}')
    # nothing of the layer itself may leak into the build
    small = np.load(tb.TABLE_PATH, mmap_mode='r')[:tb.OFFSETS[args.pieces]].copy()
    if args.check is None:
        build(args.out, args.pieces, small, args.threads, only)
    else:
        bad = 0
        for m in only or pairs(args.pieces):
            for x in sorted({m, m[2:] + m[:2]}):
                start = time.time()
                legal, wrong = check(args.out, x, small, args.threads, args.check or None)
                bad += wrong
                print(f'{x}: {legal:,} positions checked, {wrong} wrong, {time.time() - start:.0f}s', flush=True)
        raise SystemExit(bad > 0)
