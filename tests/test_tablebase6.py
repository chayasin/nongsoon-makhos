"""The layer-by-layer endgame solver (makhos/engine/tablebase6.py). Most tests build tiny tables from nothing."""
import os

import numpy as np
import pytest

from makhos.engine import tablebase as tb
from makhos.engine import tablebase6 as t6
from makhos.engine.rules import P1
from tests.test_tablebase import engine_children, random_boards


def material(board):
    return tuple(int(np.sum(board == p)) for p in (1, 2, -1, -2))


def lookup(folder, below):
    """Value of any board of the layer in this folder, or below it."""
    files = {}

    def value(board):
        board = np.array(board, np.int8)
        if not (board > 0).any():
            return -1
        m = material(board)
        if not os.path.exists(t6.file_of(folder, m)):
            return int(below[tb.index_of(board, False)])
        if m not in files:
            files[m] = t6.read(folder, m)
        return int(files[m][t6.locate(board, False)])
    return value


@pytest.fixture(scope='module')
def small(tmp_path_factory):
    """2 and 3 pieces, built from nothing: (folder of the 3-piece layer, flat table with 2 pieces)."""
    two, three = (str(tmp_path_factory.mktemp(name)) for name in ('two', 'three'))
    t6.build(two, 2, np.zeros(tb.OFFSETS[2], np.int8), 1)
    value, board = lookup(two, None), np.zeros(32, np.int8)
    below = np.full(tb.OFFSETS[3], tb.INVALID, np.int8)
    for i in range(len(below)):
        tb.decode(i, board)
        if tb.is_legal_position(board):
            below[i] = value(board)
    t6.build(three, 3, below, 2)
    return three, below


def test_classes_come_after_the_ones_they_need():
    for pieces in range(2, 7):
        order = {}
        for i, (a, b, c, d) in enumerate(t6.pairs(pieces)):
            order[a, b, c, d] = order[c, d, a, b] = i
        assert len(order) == sum(1 for a in range(pieces + 1) for b in range(pieces + 1 - a)
                                 for c in range(pieces + 1 - a - b) if 0 < a + b < pieces)
        for (a, b, c, d), i in order.items():
            assert a == 0 or order[a - 1, b + 1, c, d] < i


def test_order_round_trip():
    back = np.zeros(32, np.int8)
    for board in random_boards(np.random.default_rng(6), 3000, (2, 6)):
        m, index = material(board), t6.locate(board, False)
        assert 0 <= index < t6.class_size(*m)
        assert t6.unlocate(*m, index, back) and (back == board).all()
        assert t6.locate((-board[::-1]).copy(), True) == index


def test_three_pieces_agree_with_the_reference_rules(small):
    value = lookup(*small)
    for board in random_boards(np.random.default_rng(7), 1500, (3, 3)):
        kids = [value(child) for child in engine_children(board, P1)]
        lost = [-v for v in kids if v < 0]
        expected = min(lost) if lost else 0 if 0 in kids else -(max(kids, default=-1) + 2)
        assert value(board) == expected, board


def test_check_passes_and_finds_a_single_wrong_entry(small):
    folder, below = small
    for m in t6.pairs(3):
        assert t6.check(folder, m, below, 2)[1] == 0
    m = (1, 1, 0, 1)
    own, same, up = t6.read(folder, m), t6.read(folder, (0, 1, 1, 1)), t6._promoted(folder, *m)
    own[12345] = 0 if own[12345] else 1
    assert t6.count_wrong(np.arange(len(own)), *m, own, below, same, up)[1] == 1


def test_goes_on_after_an_interruption(small, tmp_path):
    folder, below = small
    all_pairs = t6.pairs(3)
    t6.build(tmp_path, 3, below, 1, only=all_pairs[:2])
    first = t6.file_of(tmp_path, all_pairs[0])
    before = os.stat(first).st_mtime_ns
    open(t6.file_of(tmp_path, all_pairs[2]) + '.tmp', 'wb').write(b'half a file')
    t6.build(tmp_path, 3, below, 1)
    assert os.stat(first).st_mtime_ns == before  # not solved again
    for m in all_pairs:
        for x in (m, m[2:] + m[:2]):
            assert np.array_equal(t6.read(folder, x), t6.read(tmp_path, x))


def test_long_wins_stay_wins(small):
    """No table with 5 pieces has a win over 99 plies, so pretend that every promotion wins 1000 plies later."""
    _, below = small
    a, b, c, d = m = (1, 0, 0, 1)
    white, black = (np.full(t6.class_size(*x), t6.IMPOSSIBLE, np.int16) for x in (m, (0, 1, 1, 0)))
    up, none = np.full(t6.class_size(0, 1, 0, 1), -1001, np.int16), np.zeros(0, np.int16)  # lost in 1000
    steps, longest = t6._steps_to_go(a, c, False), 0
    for level in range(steps.max() + 1):
        longest = max(longest, t6.solve_slices(np.flatnonzero(steps == level), a, b, c, d, below, white, black, up, none))
    assert longest > 1000 and white[white != t6.IMPOSSIBLE].max() > 1000
    everything = np.arange(len(white))
    assert t6.count_wrong(everything, a, b, c, d, white, below, black, up)[1] == 0
    assert t6.count_wrong(everything[:len(black)], c, d, a, b, black, below, white, none)[1] == 0
    stored = t6.pack(white, longest)
    assert stored.dtype == np.int16 and np.array_equal(t6.unpack(stored), white)


def test_half_distances_fit():
    odd = np.arange(1, 251, 2)
    x = np.concatenate([[0, t6.IMPOSSIBLE], odd, -odd, [-251]]).astype(np.int16)  # -251: lost in 250
    stored = t6.pack(x, 250)
    assert stored.dtype == np.int8 and np.array_equal(t6.unpack(stored), x)
    assert t6.pack(x, 251).dtype == np.int16


def test_four_pieces_equal_the_full_table(tmp_path):
    table = np.load(tb.TABLE_PATH, mmap_mode='r')[:tb.OFFSETS[5]].copy()
    t6.build(tmp_path, 4, table[:tb.OFFSETS[4]], 2)
    legal = int(np.sum(table[tb.OFFSETS[4]:] != tb.INVALID))
    assert t6.compare(tmp_path, 4, table, 2) == (legal, 0)
