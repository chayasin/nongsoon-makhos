"""The small endgame table must give the same results as the full one."""
import os

import numpy as np
import pytest

from makhos.engine import small_table as st
from makhos.engine import tablebase as tb
from tests.test_tablebase import random_boards


def made(step):
    if not os.path.exists(st.small_path(step)):
        pytest.skip(f'needs the small table: python -m makhos.engine.small_table {step}')
    return st.load(step=step)


def test_has_capture_agrees_with_the_move_generator():
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    for board in random_boards(np.random.default_rng(3), 3000, (2, 12)):
        n = tb.generate(board, out, acts)
        captures = n > 0 and np.count_nonzero(out[0]) < np.count_nonzero(board)
        assert st.has_capture(board) == captures, board


@pytest.mark.parametrize('step', [0, 2])
def test_same_answers_as_the_full_table(step):
    table, small = tb.load(), made(step)
    assert np.array_equal(small.few, table[:st.LOW])  # 2 to 4 pieces, distances included
    for board in random_boards(np.random.default_rng(4), 20000, (2, 5)):
        exact = int(table[tb.index_of(board, False)])
        assert st.result(small, board) == np.sign(exact), board
        if step == 2:
            assert st.value(small, board) == exact, board


def test_wins_a_long_win_without_distances():
    table, small = np.asarray(tb.load()), made(0)
    engine = st.SmallTableEngine(small)
    start = st.LOW + int(np.argmax(np.where(table[st.LOW:] == tb.INVALID, 0, table[st.LOW:])))
    board = np.zeros(32, np.int8)
    tb.decode(start, board)
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    clock, previous = 0, []
    for ply in range(400):
        n = tb.generate(board, out, acts)
        if n == 0:
            break
        values = [int(tb.child_value(table, out[i])) for i in range(n)]
        if ply % 2 == 0:
            action = engine.search(board, 2000, previous=previous, quiet_plies=clock)[0]
            i = int(np.nonzero(acts[:n] == action)[0][0])
            assert values[i] < 0  # the win is never given away
        else:
            i = int(np.argmax(values))
        capture = np.count_nonzero(out[i]) < np.count_nonzero(board)
        quiet = not capture and board[acts[i] // 32] == 2
        previous = previous + [st.ab.hash_board(board)] if quiet else []
        clock = clock + 1 if quiet else 0
        assert clock < st.DRAW_PLIES
        board = (-out[i][::-1]).copy()
    assert n == 0 and ply % 2 == 1  # the side without moves is the loser
