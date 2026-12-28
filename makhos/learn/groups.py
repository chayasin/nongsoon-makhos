"""
Groups of pieces that make a trick possible, whatever stands on the other squares (the owner's idea, docs/lab-notes/44-groups-of-pieces.md).

    python -m makhos.learn.groups learn --minutes 60 --out out/groups.npz        find and correct them in our own games
    python -m makhos.learn.groups test --groups out/groups.npz                   on games that were not used

A group is a move (a man from one square to another) and for each of the 32 squares what may stand there: any of empty, ours, theirs.
A trick starts from a quiet position without kings (with a capture on the board we have no choice), and it works against every capture:

    two      give one man, then take two or more in one move
    more     give two or more in up to three offers, then take two or more in one move; not less taken than given
    rom      ทิ้งร่ม as the owner likes it (note 43): give three or more in up to four offers, then take three or more in one move

How a group is found: take a board with the trick and change one square at a time; what breaks the trick is a condition. That misses
squares that matter only together. So the other squares are filled from other boards; where the trick then fails, the changes are
taken back one by one until only those are left that are needed for the failure, and the commonest of them is forbidden. Again, until
nothing fails any more.
"""
import argparse
import glob
import os
import time
from collections import Counter

import numba as nb
import numpy as np

from makhos.engine import tablebase as tb
from makhos.paths import DATA

FAMILIES = 'two', 'more', 'rom'
# offers, fewest given, most given, fewest taken at once
NEED = np.array([[1, 1, 1, 2], [3, 2, 9, 2], [4, 3, 9, 3]])
LIMIT = 4000  # positions for one question; more counts as no
EMPTY, OURS, THEIRS, ANY = 1, 2, 4, 7


# No cache=True: cached recursive numba functions crash when reloaded.
@nb.njit
def _count(b):
    n = 0
    for i in range(32):
        n += b[i] < 0
    return n


@nb.njit
def _generate(b):
    out, acts = np.empty((tb.MAX_MOVES, 32), np.int8), np.empty(tb.MAX_MOVES, np.int64)
    return out, tb.generate(b, out, acts)


@nb.njit
def _turned(b):
    t = np.empty(32, np.int8)
    for i in range(32):
        t[i] = -b[31 - i]
    return t


@nb.njit
def can_take(b):
    out, n = _generate(b)
    return n > 0 and _count(out[0]) < _count(b)


@nb.njit
def _ours(b, offers, given, taken, need, clean, left):
    left[0] -= 1
    if left[0] < 0 or given > need[2]:
        return False
    out, n = _generate(b)
    if n == 0:
        return False
    before = _count(b)
    capture = _count(out[0]) < before
    if capture and given >= need[1]:
        for k in range(n):
            now = before - _count(out[k])
            if now >= need[3] and taken + now >= given and not (clean and can_take(_turned(out[k]))):
                return True
    if not capture and offers == 0:
        return False
    for k in range(n):
        reply = _turned(out[k])
        if can_take(reply) and _theirs(reply, offers if capture else offers - 1, given, taken + before - _count(out[k]), need, clean, left):
            return True
    return False


@nb.njit
def _theirs(b, offers, given, taken, need, clean, left):
    out, n = _generate(b)
    before = _count(b)
    for k in range(n):
        if not _ours(_turned(out[k]), offers, given + before - _count(out[k]), taken, need, clean, left):
            return False
    return True


@nb.njit
def works(b, a, c, need, clean=False):
    """Does the man's move a to c start the trick on this quiet board? clean: and the opponent cannot take back after our big capture."""
    if b[a] != 1 or b[c] != 0 or c < 4:
        return False
    o = b.copy()
    o[a], o[c] = 0, 1
    reply = _turned(o)
    return can_take(reply) and _theirs(reply, need[0] - 1, 0, 0, need, clean, np.array([LIMIT]))


@nb.njit
def family(b, a, c, needs):
    """The most beautiful kind that works: 2, 1, 0, or -1."""
    for f in (2, 1, 0):
        if works(b, a, c, needs[f]):
            return f
    return -1


@nb.njit
def tricks(b, needs):
    """(from, to, family) of every trick on a quiet board without kings."""
    out, n = _generate(b)
    found = []
    if n == 0 or _count(out[0]) < _count(b):
        return found
    for i in range(32):
        if b[i] == 2 or b[i] == -2:
            return found
    for k in range(n):
        a = c = -1
        for i in range(32):
            if b[i] > 0 and out[k, i] == 0:
                a = i
            if b[i] == 0 and out[k, i] > 0:
                c = i
        f = family(b, a, c, needs) if c > 3 else -1
        if f >= 0:
            found.append((a, c, f))
    return found


@nb.njit
def _bit(v):
    return EMPTY if v == 0 else OURS if v > 0 else THEIRS


@nb.njit
def matches(boards, mask):
    """Numbers of the boards on which the group stands."""
    found = []
    for k in range(len(boards)):
        for i in range(32):
            if not mask[i] & _bit(boards[k, i]) or boards[k, i] == 2 or boards[k, i] == -2:
                break
        else:
            found.append(k)
    return np.array(found, np.int64) if found else np.empty(0, np.int64)


@nb.njit
def _single(seed, a, c, need):
    """What each square may hold if only that square is changed."""
    mask = np.zeros(32, np.int8)
    for i in range(32):
        for v in (0, 1, -1):
            if v == seed[i]:
                mask[i] |= _bit(v)
                continue
            if i == a or i == c or (v == 1 and i < 4) or (v == -1 and i > 27):
                continue
            x = seed.copy()
            x[i] = v
            if can_take(x) or works(x, a, c, need):  # with a capture on the board nobody asks for the trick
                mask[i] |= _bit(v)
        if i != a and i != c and ((i < 4 and mask[i] == EMPTY | THEIRS) or (i > 27 and mask[i] == EMPTY | OURS)):
            mask[i] = ANY  # what is missing cannot stand there anyway
    return mask


@nb.njit
def _fill(seed, mask, other):
    """The group from `seed` with the other squares as on `other`, or None-like (first square 9) if a side has more than 8 pieces."""
    x = seed.copy()
    ours = theirs = 0
    for i in range(32):
        v = other[i]
        if (v == 1 or v == -1 or v == 0) and mask[i] & _bit(v):
            x[i] = v
        ours += x[i] > 0
        theirs += x[i] < 0
    if ours > 8 or theirs > 8:
        x[0] = 9
    return x


@nb.njit
def _tries(seed, mask, a, c, need, others):
    """(boards asked, the boards where the trick fails)."""
    bad = np.empty((len(others), 32), np.int8)
    asked = failed = 0
    for k in range(len(others)):
        x = _fill(seed, mask, others[k])
        if x[0] == 9 or can_take(x):
            continue
        asked += 1
        if not works(x, a, c, need):
            bad[failed] = x
            failed += 1
    return asked, bad[:failed]


@nb.njit
def _blame(seed, x, a, c, need, order):
    """The squares whose change from the seed is needed for the failure on x."""
    x = x.copy()
    for i in order:
        if x[i] != seed[i]:
            v = x[i]
            x[i] = seed[i]
            if can_take(x) or works(x, a, c, need):
                x[i] = v
    return x


def correct(seed, a, c, need, others, rng, rounds=12, batch=300, good=0.99):
    """(mask, share of filled boards where it works) of the group behind the trick on `seed`."""
    mask, share = _single(seed, a, c, need), 0.0
    for _ in range(rounds):
        asked, bad = _tries(seed, mask, a, c, need, others[rng.integers(len(others), size=batch)])
        share = 1 - len(bad) / asked if asked else 0.0
        if share >= good:
            break
        blamed = []
        for x in bad[:40]:
            y = _blame(seed, x, a, c, need, rng.permutation(32))
            blamed.append({(i, int(y[i])) for i in np.flatnonzero(y != seed)})
        while blamed:
            (i, v), _ = Counter(z for s in blamed for z in s).most_common(1)[0]
            mask[i] &= ~_bit(v)
            blamed = [s for s in blamed if (i, v) not in s]
    return mask, share


def merged(found):
    """found: [(family, a, c, mask, times)]. Equal groups are added up; a group that is a special case of another joins it."""
    total = Counter()
    for f, a, c, mask, n in found:
        total[f, a, c, np.asarray(mask, np.int8).tobytes()] += n
    rows = sorted(total.items(), key=lambda r: -sum(bin(x).count('1') for x in r[0][3]))  # the loosest first
    kept = {}
    for (f, a, c, key), n in rows:
        mask = np.frombuffer(key, np.int8)
        general = [k for k in kept.get((f, a, c), []) if not (mask & ~k[0]).any()]
        for k in general[:1]:
            k[1] += n
        if not general:
            kept.setdefault((f, a, c), []).append([mask, n])
    return sorted(((f, a, c, m, n) for (f, a, c), rows in kept.items() for m, n in rows), key=lambda r: -r[4])


def places(a, c, mask):
    """
    The group as conditions relative to the square it starts from, in each of its two directions (left and right exchanged):
    ({(rows, columns): what may stand there}, ...). The move itself is one of them, so the smaller form is the name of the shape.
    """
    r, q = divmod(a, 4)
    q = 2 * q + (r % 2 == 0)
    there = {}
    for i in np.flatnonzero(mask != ANY):
        y, x = divmod(int(i), 4)
        there[y - r, 2 * x + (y % 2 == 0) - q] = int(mask[i])
    there[0, 0] = 9
    return there, {(y, -x): v for (y, x), v in there.items()}


def same_shape(g, h, hard=True):
    """
    Is h the group g moved on the board, perhaps with left and right exchanged? Every condition has to be the same, except those
    that fall off the edge. hard: only the squares that must be ours, theirs or empty count, which is what a person sees; the others
    ("not theirs" and so on) are the exceptions to look out for, and differ from place to place.
    """
    if g[0] != h[0]:
        return False
    one, (two, _) = places(*g[1:4]), places(*h[1:4])
    if hard:
        one, two = [{p: v for p, v in form.items() if v in (EMPTY, OURS, THEIRS, 9)} for form in one], {p: v for p, v in two.items() if v in (EMPTY, OURS, THEIRS, 9)}
    rg, rh = divmod(g[1], 4), divmod(h[1], 4)
    column = lambda p: 2 * p[1] + (p[0] % 2 == 0)

    def on(p, at, flip):
        y, x = at[0] + p[0], column(at) + (-p[1] if flip else p[1])
        return 0 <= y < 8 and 0 <= x < 8
    for flip in (False, True):
        form = one[flip]
        if (all(two.get(p) == v or not on(p, rh, False) for p, v in form.items())
                and all(form.get(p) == v or not on(p, rg, flip) for p, v in two.items())):
            return True
    return False


def shapes(groups, hard=True):
    """For each group the number of its shape."""
    of, heads = [], []
    for g in groups:
        k = next((k for k, h in enumerate(heads) if same_shape(h, g, hard)), None)
        if k is None:
            k = len(heads)
            heads.append(g)
        of.append(k)
    return of


def sketch(a, c, mask):
    """A picture: A from, B to, o ours, x theirs, . empty, - not theirs, + not ours, * occupied; blank is anything."""
    signs = {EMPTY: '.', OURS: 'o', THEIRS: 'x', EMPTY | OURS: '-', EMPTY | THEIRS: '+', OURS | THEIRS: '*', ANY: ' '}
    rows = []
    for y in range(8):
        row = ['  '] * 8
        for x in range(4):
            i = 4 * y + x
            row[2 * x + (y % 2 == 0)] = 'A ' if i == a else 'B ' if i == c else signs[int(mask[i])] + ' '
        rows.append(''.join(row).rstrip())
    return rows


def boards_of(files, most, rng):
    """Different quiet boards without kings from self-play files, at most `most` from each."""
    found = []
    for f in files:
        with np.load(f) as d:
            b = d['boards']
        b = b[(np.abs(b) < 2).all(1)]
        found.append(b[rng.permutation(len(b))[:most]].copy())
        del b
    return np.unique(np.concatenate(found), axis=0)


def save(path, groups, **more):
    np.savez_compressed(path, family=np.array([g[0] for g in groups], np.int8), start=np.array([g[1] for g in groups], np.int8), to=np.array([g[2] for g in groups], np.int8),
                        mask=np.array([g[3] for g in groups], np.int8).reshape(-1, 32), times=np.array([g[4] for g in groups]), **more)


def load(path):
    with np.load(path) as d:
        return [(int(f), int(a), int(c), m, int(n)) for f, a, c, m, n in zip(d['family'], d['start'], d['to'], d['mask'], d['times'])]


# ---------------------------------------------------------------- learning and testing

def learn(boards, minutes, rng, say=print):
    """Goes through the boards; a trick that no known group explains gives a new group. Returns (groups, boards read, tricks of each family, how many were explained)."""
    known, seen, explained, end, told = {}, Counter(), Counter(), time.time() + 60 * minutes, 0
    refused = read = 0
    for b in boards:
        if time.time() > end:
            break
        read += 1
        for a, c, f in tricks(b, NEED):
            seen[f] += 1
            rows = known.setdefault((f, a, c), [])
            hit = next((r for r in rows if len(matches(b[None], r[0]))), None)
            if hit:
                hit[1] += 1
                explained[f] += 1
                continue
            mask, share = correct(b, a, c, NEED[f], boards, rng)
            if share >= 0.95:
                rows.append([mask, 1])
            else:
                refused += 1
        if read >= told + 20000:
            told = read
            say(f'{read:,} boards, tricks {[seen[f] for f in range(3)]}, explained by an earlier group {[explained[f] for f in range(3)]}, '
                f'{sum(map(len, known.values())):,} groups, {refused} refused')
    found = merged([(f, a, c, m, n) for (f, a, c), rows in known.items() for m, n in rows])
    return found, read, [seen[f] for f in range(3)], [explained[f] for f in range(3)]


def tested(boards, groups):
    """[(boards on which the group stands, works, works and the opponent cannot take back)]"""
    out = []
    for f, a, c, mask, _ in groups:
        at = matches(boards, mask)
        ok = [i for i in at if works(boards[i], a, c, NEED[f])]
        out.append((len(at), len(ok), sum(works(boards[i], a, c, NEED[f], True) for i in ok)))
    return np.array(out).reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['learn', 'test'])
    ap.add_argument('--games', default=os.path.join(DATA, 'round15', 'games'))
    ap.add_argument('--files', type=int, default=20, help='learn: from the first so many files; test: on the last 5')
    ap.add_argument('--each', type=int, default=20000, help='boards from each file')
    ap.add_argument('--minutes', type=float, default=60)
    ap.add_argument('--groups')
    ap.add_argument('--out')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    rng, files = np.random.default_rng(a.seed), sorted(glob.glob(os.path.join(a.games, '*.npz')))
    if a.files + 5 > len(files):
        raise SystemExit(f'only {len(files)} files')
    if a.what == 'learn':
        boards = boards_of(files[:a.files], a.each, rng)
        boards = boards[rng.permutation(len(boards))]
        groups, read, seen, explained = learn(boards, a.minutes, rng, lambda s: print(s, flush=True))
        save(a.out, groups, read=read, seen=seen, explained=explained)
        for f in range(3):
            print(f'{FAMILIES[f]}: {seen[f]:,} on {read:,} boards, {sum(g[0] == f for g in groups):,} groups, {explained[f] / max(1, seen[f]):.0%} explained by an earlier one')
        return
    groups = load(a.groups)
    old = {b.tobytes() for b in boards_of(files[:a.files], 10 ** 9, rng)}
    boards = boards_of(files[-5:], a.each, rng)
    boards = boards[[b.tobytes() not in old for b in boards]]
    del old
    there = Counter(f for b in boards for f in {t[2] for t in tricks(b, NEED)})
    for f in range(3):
        mine = [g for g in groups if g[0] == f]
        r = tested(boards, mine)
        n = r.sum(0)
        print(f'{FAMILIES[f]}: on {there[f]:,} of {len(boards):,} new boards. {len(mine):,} groups stood {n[0]:,} times, worked {n[1]:,} ({n[1] / max(1, n[0]):.1%}), '
              f'no way to take back {n[2] / max(1, n[1]):.0%}')
        covered = np.zeros(len(boards), bool)
        for k, (_, x, c, mask, _) in enumerate(mine, 1):
            covered[matches(boards, mask)] = True
            if k in (10, 30, 100, 300, 1000, 3000, len(mine)):
                print(f'   the {k:,} commonest: worked {r[:k, 1].sum() / max(1, r[:k, 0].sum()):.1%} of {r[:k, 0].sum():,}; on {covered.mean():.2%} of all boards')


if __name__ == '__main__':
    main()
