import numpy as np
import pytest

from makhos.engine.alphabeta import AlphaBeta
from makhos.engine.rules import MakhosState
from makhos.play.styles import REPEATS_FROM, choose
from tests.test_styles import position


@pytest.fixture(scope='module')
def engine():
    return AlphaBeta()


def used(engine):
    return int(np.count_nonzero(engine.tt_key))


def test_cache_is_kept_only_on_request(engine):
    state = choose(MakhosState(), 'master', engine, nodes=20000).state
    before = used(engine)
    choose(state, 'master', engine, nodes=500, keep=True)
    assert used(engine) >= before
    choose(state, 'master', engine, nodes=500)
    assert used(engine) < before


def test_cache_is_emptied_when_positions_can_repeat(engine):
    state = position("""
        .....X..
        x.......
        ........
        ........
        ........
        ........
        .......o
        ..O.....""".replace('\n        ', '\n'))
    for _ in range(REPEATS_FROM):  # only kings move, so earlier positions count
        state.make_move(next(m for m in state.get_legal_moves() if abs(state.board[m[0][0]][m[0][1]]) != 1 and len(m) == 2))
    choose(MakhosState(), 'master', engine, nodes=50000)
    before = used(engine)
    choose(state, 'master', engine, nodes=300, keep=True)
    assert used(engine) < before
