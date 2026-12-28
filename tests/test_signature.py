"""The names of tricks: the same trick has the same name wherever it stands, another trick has another."""
import numpy as np

from makhos.play import signature as sg
from makhos.play.board import moves
from makhos.play.sacrifice import can_capture
from tests.test_umbrella import board

# 22-18 has to be taken by 15x22, and 26x10 takes two; it can also stand one row higher, and in the mirror
GIVE_ONE_TAKE_TWO = """
........
........
........
..x.x...
........
..o.o...
...o....
....o...
"""


def random_boards(n, pieces=12, kings=2, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        b = np.zeros(32, np.int8)
        s = rng.permutation(np.arange(4, 28))[:pieces]
        b[s[::2]], b[s[1::2]] = 1, -1
        for k in rng.integers(pieces, size=kings):
            b[s[k]] = np.sign(b[s[k]]) * 2
        yield b


def moved(square, dr, dc, mirror):
    """The square after a shift, and a mirror before it; None if it leaves the board."""
    r, c = divmod(square, 4)
    c = c * 2 + (r % 2 == 0)
    r, c = r + dr, (-c if mirror else c) + dc
    if not (0 <= r < 8 and 0 <= c < 8):
        return None
    assert (r + c) % 2
    return r * 4 + c // 2


def elsewhere(b, line, acts, dr, dc, mirror):
    """The same line on a board that holds only the pieces it uses, shifted; None if it does not fit."""
    def turn(x, theirs):
        return -x[::-1] if theirs else x
    views = [b] + [turn(x, i % 2) for i, x in enumerate(line)]
    ways = [(a // 32, a % 32) if i % 2 == 0 else (31 - a // 32, 31 - a % 32) for i, a in enumerate(acts)]
    used = {s for w in ways for s in w} | {s for x, y in zip(views, views[1:]) for s in range(32) if x[s] != y[s]}
    to = {s: moved(s, dr, dc, mirror) for s in used}
    if None in to.values():
        return None
    new = np.zeros((len(views), 32), np.int8)
    for i, x in enumerate(views):
        for s in used:
            new[i, to[s]] = x[s]
    now = [(to[x], to[y]) if i % 2 == 0 else (31 - to[x], 31 - to[y]) for i, (x, y) in enumerate(ways)]
    after = np.array([turn(x, i % 2) for i, x in enumerate(new[1:])])
    for i, x in enumerate(after):  # a landing square in between may have left the board
        if not (moves(np.ascontiguousarray(turn(new[i], i % 2)))[0] == x).all(1).any():
            return None
    return new[0], after, np.array([x * 32 + y for x, y in now])


def names(b, line, acts):
    lines, moves_ = np.zeros((sg.STEPS + 2, 32), np.int8), np.zeros(sg.STEPS + 2, np.int64)
    lines[:len(line)], moves_[:len(acts)] = line, acts
    return sg._names(np.ascontiguousarray(b), lines, moves_, len(line), True, np.zeros((sg.STEPS + 2, 6), np.int64))


def test_quick_looks_agree_with_the_move_generator():
    for b in random_boards(400):
        assert sg._can_take(b) == can_capture(b)
        if not can_capture(b):
            out, acts = np.zeros((256, 32), np.int8), np.zeros(256, np.int64)
            n = sg._quiet(b, out, acts, 256)
            assert np.array_equal(out[:n], moves(b)[0]) and np.array_equal(acts[:n], moves(b)[1])


def test_the_same_trick_elsewhere_has_the_same_name():
    same = 0
    for b in random_boards(1500):
        for t in sg.tricks(b):
            if t['cut']:
                continue
            assert names(b, t['line'], t['acts']) == (t['place'], t['pattern'], t['idea'], t['theme'])
            for dr in range(-2, 3):
                for dc in range(-3, 10):
                    for mirror in (False, True):
                        if (dr + dc) % 2 != 0:
                            continue  # a dark square would become a light one
                        there = elsewhere(b, t['line'], t['acts'], dr, dc, mirror)
                        if there is None:
                            continue
                        place, pattern, idea, theme = names(*there)
                        assert (pattern, idea, theme) == (t['pattern'], t['idea'], t['theme'])
                        assert (place == t['place']) == (not mirror and dr == dc == 0) or mirror
                        same += 1
    assert same > 200


def test_found_on_the_board_in_both_places():
    b = board(GIVE_ONE_TAKE_TWO)
    here = [t for t in sg.tricks(b)]
    assert here, 'the example has to be a trick'
    up, mirrored = np.zeros(32, np.int8), np.zeros(32, np.int8)
    for s in np.flatnonzero(b):
        up[moved(s, -1, -1, False)], mirrored[moved(s, 0, 8, True)] = b[s], b[s]
    for other in (up, mirrored):
        there = sg.tricks(other)
        assert {t['pattern'] for t in here} & {t['pattern'] for t in there}
        assert {t['idea'] for t in here} & {t['idea'] for t in there}
        assert not {t['place'] for t in here} & {t['place'] for t in there}


def test_pieces_that_do_not_take_part_do_not_matter():
    b = board(GIVE_ONE_TAKE_TWO)
    more = b.copy()
    more[[0, 31]] = -1, 1
    assert {t['pattern'] for t in sg.tricks(b)} <= {t['pattern'] for t in sg.tricks(more)}


def test_different_ideas_have_different_names():
    seen = {}
    for b in random_boards(1500, seed=1):
        for t in sg.tricks(b):
            if not t['cut']:
                seen.setdefault(t['idea'], set()).add(t['says'])
    assert len(seen) > 100
    assert max(map(len, seen.values())) <= 2  # as it is, and in the mirror
    said = [s for x in seen.values() for s in x]
    assert len(said) == len(set(said))


def test_the_line_is_the_best_for_both_sides():
    def value(b, mine, start, given, big, king, caught, offers):
        """The same rules without any short cut."""
        outs, acts = moves(b)
        net = ((b == 1).sum() - (b == -1).sum() + 3 * ((b == 2).sum() - (b == -2).sum())) * (1 if mine else -1) - start
        look = 2 * max(0, big - 1) + given + 4 * caught
        if len(outs) == 0:
            return (net + (-100 if mine else 100)) * 1000 + look
        taken = (b < 0).sum() - (outs < 0).sum(1)
        if not taken[0] and (not mine or not offers):
            return net * 1000 + look
        results = [net * 1000 + look] if mine and not taken[0] else []
        for o, n, a in zip(outs, taken, acts):
            now = -o[::-1]
            if mine:
                if not taken[0] and not can_capture(now):
                    continue
                hit = king >= 0 and o[king] == 0
                results.append(value(now, False, start, given, max(big, n), -1 if hit else king, caught or hit, offers - (not taken[0])))
            else:
                new = 31 - int(a) % 32 if (king >= 0 and o[31 - king] != 2) or (o == 2).sum() > (b == 2).sum() else king
                results.append(value(now, True, start, given + n, big, new, caught, offers))
        return max(results) if mine else min(results)

    checked = 0
    for b in random_boards(60, pieces=10, kings=1, seed=2):
        if can_capture(b):
            continue
        found = {t['move']: t for t in sg.tricks(b, limit=10 ** 6) if not t['cut']}
        start = int((b == 1).sum() - (b == -1).sum() + 3 * ((b == 2).sum() - (b == -2).sum()))
        for i, o in enumerate(moves(b)[0]):
            if can_capture(-o[::-1]):
                crown = 2 if (o == 2).sum() > (b == 2).sum() else 0
                v = value(-o[::-1], False, start + crown, 0, 0, -1, False, sg.OFFERS - 1)
                if i in found:
                    t = found[i]
                    assert v == (t['net'] - crown) * 1000 + 2 * max(0, t['big'] - 1) + t['given'] + 4 * (t['kind'] == 'rom')
                    checked += 1
                else:
                    assert v < 0 or v % 1000 <= 6
    assert checked > 5
