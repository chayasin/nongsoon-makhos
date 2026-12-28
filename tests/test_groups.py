"""Groups of pieces that make a trick possible."""
import numpy as np

from makhos.learn import groups as G
from makhos.play.board import moves
from makhos.play.sacrifice import can_capture


def random_board(rng, least=4, most=8):
    b = np.zeros(32, np.int8)
    ours = rng.choice(np.arange(4, 32), rng.integers(least, most + 1), replace=False)
    b[ours] = 1
    free = np.flatnonzero(b[:28] == 0)
    b[rng.choice(free, rng.integers(least, most + 1), replace=False)] = -1
    return b


def quiet_with_tricks(rng, family, count):
    found = []
    while len(found) < count:
        b = random_board(rng)
        found += [(b, a, c) for a, c, f in G.tricks(b, G.NEED) if f == family]
    return found


def two_by_hand(b, a, c):
    """Give one, take two at once, written without the code under test."""
    o = b.copy()
    o[a], o[c] = 0, 1
    turned = -o[::-1]
    if not can_capture(turned):
        return False
    for reply in moves(turned)[0]:
        ours = -reply[::-1]
        if (o > 0).sum() - (ours > 0).sum() != 1:
            return False
        after = moves(ours)[0]
        if not len(after) or (ours < 0).sum() - (after < 0).sum(1).min() < 2:
            return False
    return True


def test_two_is_what_it_says():
    rng, yes = np.random.default_rng(0), 0
    for _ in range(1500):
        b = random_board(rng)
        if can_capture(b):
            continue
        for a in np.flatnonzero(b == 1):
            for c in np.flatnonzero(b[:a] == 0):
                if c > 3 and any(np.array_equal(o, np.where(np.arange(32) == a, 0, np.where(np.arange(32) == c, 1, b))) for o in moves(b)[0]):
                    assert G.works(b, a, c, G.NEED[0]) == two_by_hand(b, a, c)
                    yes += two_by_hand(b, a, c)
    assert yes > 10


def plain(b, ours, offers, given, taken, least_given, least_taken):
    """The definition once more, without shortcuts: can we force it, b seen by the side to move?"""
    outs = moves(b)[0]
    n = (b < 0).sum() - (outs < 0).sum(1)
    if not ours:
        return n[0] > 0 and all(plain(-o[::-1], True, offers, given + k, taken, least_given, least_taken) for o, k in zip(outs, n))
    if len(outs) and n[0] and given >= least_given and any(k >= least_taken and taken + k >= given for k in n):
        return True
    return len(outs) > 0 and (n[0] > 0 or offers > 0) and any(
        plain(-o[::-1], False, offers - (n[0] == 0), given, taken + k, least_given, least_taken) for o, k in zip(outs, n))


def test_the_longer_tricks_are_what_they_say():
    rng = np.random.default_rng(3)
    for family, offers, given, taken in ((1, 3, 2, 2), (2, 4, 3, 3)):
        for b, a, c in quiet_with_tricks(rng, family, 6):
            for k in np.flatnonzero(b[:a] == 0):  # this move and others of the same man
                o = b.copy()
                o[a], o[k] = 0, 1
                if k > 3 and any(np.array_equal(o, x) for x in moves(b)[0]):
                    assert G.works(b, a, k, G.NEED[family]) == bool(plain(-o[::-1], False, offers - 1, 0, 0, given, taken))
            assert G.works(b, a, c, G.NEED[family])


def test_a_corrected_group_works_on_boards_it_never_saw():
    rng = np.random.default_rng(5)
    others, new = np.array([random_board(rng) for _ in range(3000)]), np.array([random_board(rng) for _ in range(3000)])
    before = after = asked = 0
    for f in (0, 1):
        for b, a, c in quiet_with_tricks(rng, f, 8):
            mask, share = G.correct(b, a, c, G.NEED[f], others, rng)
            assert mask[a] == G.OURS and mask[c] == G.EMPTY and len(G.matches(b[None], mask))
            if share < 0.95:
                continue
            first = G._single(b, a, c, G.NEED[f])
            n, bad = G._tries(b, mask, a, c, G.NEED[f], new)
            m, worse = G._tries(b, first, a, c, G.NEED[f], new)
            asked, after, before = asked + n, after + len(bad), before + len(worse)
    assert asked > 1000 and after / asked < 0.03 and after < before


def test_a_special_case_joins_the_general_group():
    wide = np.full(32, G.ANY, np.int8)
    wide[20], wide[17] = G.OURS, G.EMPTY
    narrow = wide.copy()
    narrow[13] = G.THEIRS
    other = narrow.copy()
    other[14] = G.THEIRS
    found = G.merged([(0, 20, 17, narrow, 3), (0, 20, 17, wide, 1), (1, 20, 17, other, 2), (0, 20, 17, narrow, 1)])
    assert [(g[0], g[4]) for g in found] == [(0, 5), (1, 2)]


def moved(conditions, r, q, flip=False):
    """(from, to, mask) with the conditions {(rows, columns): bits} around row r, column q; what is off the board is left out."""
    mask = np.full(32, G.ANY, np.int8)
    where = {}
    for (y, x), v in conditions.items():
        y, x = r + y, q + (-x if flip else x)
        if 0 <= y < 8 and 0 <= x < 8:
            mask[4 * y + x // 2] = v
            where[y - r, (x - q) * (-1 if flip else 1)] = 4 * y + x // 2
    return where[0, 0], where[-1, 1], mask


def test_the_same_group_elsewhere_or_mirrored_is_one_shape():
    form = {(0, 0): G.OURS, (-1, 1): G.EMPTY, (-2, 2): G.THEIRS, (1, 1): G.EMPTY, (2, 0): G.OURS, (-2, 0): G.EMPTY | G.OURS}
    here, there, turned = moved(form, 5, 2), moved(form, 4, 5), moved(form, 5, 4, True)
    edge = moved(form, 6, 1)  # one condition falls off the board
    changed = moved({**form, (2, 0): G.THEIRS}, 5, 4)
    groups = [(0, *g, 1) for g in (here, there, turned, edge, changed)]
    assert G.shapes(groups) == G.shapes(groups, hard=False) == [0, 0, 0, 0, 1]
    wary = moved({**form, (-2, 0): G.EMPTY}, 5, 4), moved({**form, (0, 2): G.EMPTY | G.THEIRS}, 5, 4)
    groups = [(0, *g, 1) for g in (here, *wary)]
    assert G.shapes(groups) == [0, 1, 0] and G.shapes(groups, hard=False) == [0, 1, 2]
    assert not G.same_shape((1, *here, 1), groups[0])


def test_saved_groups_come_back(tmp_path):
    mask = np.full(32, G.ANY, np.int8)
    G.save(tmp_path / 'g.npz', [(2, 20, 17, mask, 5)], read=9)
    f, a, c, m, n = G.load(tmp_path / 'g.npz')[0]
    assert (f, a, c, n) == (2, 20, 17, 5) and (m == mask).all()
