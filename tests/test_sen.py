import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine import tablebase as tb
from engine.alphabeta import AlphaBeta
from play.board import moves
from play.sen import is_sen

pytestmark = pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason='needs the endgame table')


def board(text):
    ch = {'.': 0, 'o': 1, 'O': 2, 'x': -1, 'X': -2}
    rows = text.split()
    return np.array([ch[rows[i // 4][(i % 4) * 2 + (i // 4 % 2 == 0)]] for i in range(32)], np.int8)


@pytest.fixture(scope='module')
def engine():
    return AlphaBeta()


# from a live game: a man is given and never taken back, and we stay in the game
BEFORE = ".x...x.. ........ ...o.x.x ..x..... ........ o.o...o. ........ ..o...o."
AFTER = ".x...x.. ........ ...o.x.x ..x..... .o...... ..o...o. ........ ..o...o."


def test_known_sen(engine):
    assert is_sen(engine, board(BEFORE), board(AFTER))


def test_opening_moves_and_captures_are_not(engine):
    b = np.zeros(32, np.int8)
    b[:8], b[24:] = -1, 1
    assert not any(is_sen(engine, b, o) for o in moves(b)[0])


def test_trickster_and_risky_look_for_it():
    from play.styles import STYLES
    assert {n for n, s in STYLES.items() if s.sen is not None} == {'trickster', 'risky'}
    assert STYLES['trickster'].sen < STYLES['risky'].sen  # Trickster has to stay strong
