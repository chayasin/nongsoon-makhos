"""Real sacrifices and gifts: telling them apart, how deep they are."""
import os

import numpy as np
import pytest

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import AlphaBeta
from makhos.engine.rules import MakhosState
from makhos.play import forced
from makhos.play.board import moves
from makhos.play.umbrella import find_rom
from tests.test_sen import AFTER, BEFORE, board
from tests.test_styles_flair import ROM, SHOT_FOR_TWO

needs_table = pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason='needs the endgame table')


@pytest.fixture(scope='module')
def engine():
    return AlphaBeta()


def the_rom(b):
    return next(iter(find_rom(b)))


@needs_table
def test_material_comes_back_after_a_rom_but_not_soon_after_a_sen(engine):
    b = board(ROM)
    back = forced.comes_back(engine, b, moves(b)[0][the_rom(b)])
    assert 3 <= back <= 10
    engine.reset()
    later = forced.comes_back(engine, board(BEFORE), board(AFTER))
    assert later is None or later > 8


def test_seen_from_is_the_depth_from_which_it_stays_the_choice():
    class Fake:
        chosen = [7, 3, 7, 7, 7]

        def search(self, board, max_nodes, max_depth):
            return self.chosen[max_depth - 1], 0, max_depth, 1
    assert forced.seen_from(Fake(), None, 7, 5) == 3
    assert forced.seen_from(Fake(), None, 3, 5) is None


@needs_table
def test_a_trick_is_a_gift_if_the_move_before_was_a_mistake(monkeypatch):
    class Fake:
        had = 0

        def reset(self):
            pass

        def search(self, board, max_nodes=0, max_depth=60):
            return int(moves(board)[1][0]), -self.had, max_depth, 1
    b, fake = board(ROM), Fake()
    monkeypatch.setattr(forced, 'comes_back', lambda *_: 5)
    k = the_rom(b)
    for had, real in ((60, True), (57, True), (110, True), (0, False)):
        fake.had = had
        x = forced.judge(fake, b, b, k, 60, 'rom')
        assert x['real'] == real and x['sound'] == (had != 110) and x['rom'] and not x['sen'] and x['back'] == 5
    fake.had = 900
    assert forced.judge(fake, b, b, k, 900, 'rom') is None  # it was all over


def shot_state():
    rows = SHOT_FOR_TWO.split()
    return MakhosState([[{'.': 0, 'o': 1, 'O': 2, 'x': -1, 'X': -2}[c] for c in row] for row in rows])
