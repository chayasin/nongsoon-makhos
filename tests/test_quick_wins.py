"""Positions from a real game in which the engine stopped at the first win it saw and nearly forgot to finish."""
import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine import tablebase as tb

pytestmark = pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason='needs the endgame table')


def board(text):
    ch = {'.': 0, 'o': 1, 'O': 2, 'x': -1, 'X': -2}
    rows = text.split()
    return np.array([ch[rows[i // 4][(i % 4) * 2 + (i // 4 % 2 == 0)]] for i in range(32)], np.int8)


@pytest.mark.parametrize('text, plies', [
    ('........ ........ .......x x.o..... .....o.. ........ ........ ....o...', None),
    ('........ ........ .......x ..o..... .x...o.. ........ ........ ....o...', 17),
    ('........ ..o..... .......x ........ .....o.. ........ .x...... ....o...', 9),
])
def test_takes_the_quickest_win(text, plies):
    from engine.alphabeta import DECIDED, WIN, AlphaBeta
    _, score, depth, _ = AlphaBeta().search(board(text), max_nodes=500000)
    if plies:
        assert WIN - score <= plies
    assert score <= DECIDED or depth >= WIN - score


@pytest.mark.parametrize('text, action', [
    # ทิ้งร่ม the user pointed out in a live game: give two, take two and get a king; the engine before net_v3 passed it up
    ('...x.... ..x...x. .x.....x o...o... ...o...x ..o.x... ........ ....o.o.', (14, 9)),
    # give one, take two: wins sooner than the quiet way
    ('...O.... o....... .......x ......x. ...o...x ..x..... ........ ....o.X.', (1, 8)),
])
def test_finds_the_umbrella_sacrifice(text, action):
    from engine.alphabeta import AlphaBeta
    found = AlphaBeta().search(board(text), max_nodes=500000)[0]
    assert divmod(int(found), 32) == action
