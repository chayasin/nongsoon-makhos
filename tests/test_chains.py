import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine import tablebase as tb
from play.chains import edge, line, solve

pytestmark = pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason='needs the endgame table')


def board(text):
    ch = {'.': 0, 'o': 1, 'O': 2, 'x': -1, 'X': -2}
    rows = text.split()
    return np.array([ch[rows[i // 4][(i % 4) * 2 + (i // 4 % 2 == 0)]] for i in range(32)], np.int8)


# from self-play: one man behind, gives five
FIVE = "...x.x.. ........ .o.o.x.. x....... .....o.. ....o... ........ ..o.o.X."


def test_known_chain():
    b, table = board(FIVE), tb.load()
    assert edge(b) == -1 and solve(table, b) == 5
    steps = line(table, b)
    ours = [s for mine, s in steps if mine]
    assert len(ours) >= 4
    last = steps[-1][1]
    if steps[-1][0]:  # we moved last: the opponent has nothing left or is lost for certain
        them = -last[::-1]
        assert not (them > 0).any() or tb.probe(table, them) == -1


def test_no_chain_in_the_starting_position():
    b = np.zeros(32, np.int8)
    b[:8], b[24:] = -1, 1
    assert solve(tb.load(), b, limit=20000) == -1
