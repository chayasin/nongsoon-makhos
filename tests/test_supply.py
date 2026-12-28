"""makhos/measure/supply.py and supply_where.py: the tricks on a board, and what a board looks like."""
import os

import numpy as np
import pytest

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import AlphaBeta
from makhos.engine.rules import P1, MakhosState
from makhos.measure import supply, supply_where
from makhos.play import styles
from makhos.play.board import moves, to_vector
from tests.test_forced import shot_state, the_rom
from tests.test_sen import AFTER, BEFORE, board
from tests.test_styles_flair import ROM, SHOT_FOR_TWO

pytestmark = pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason='needs the endgame table')


@pytest.fixture(scope='module')
def engine():
    return AlphaBeta()


def test_candidates(engine):
    assert supply.candidates(engine, board(ROM))[the_rom(board(ROM))] == 'rom'
    assert 'shot' in supply.candidates(engine, board(SHOT_FOR_TWO)).values()
    b = board(BEFORE)
    sen = next(i for i, o in enumerate(moves(b)[0]) if np.array_equal(o, board(AFTER)))
    assert supply.candidates(engine, b)[sen] == 'slow'  # only searches can tell that nothing comes back
    assert supply.candidates(engine, to_vector(MakhosState().board, P1)) == {}


def test_why(engine):
    state, style = shot_state(), styles.get_style('trickster', chance=False)
    trick = styles.choose(state, style, engine, 20000)
    acts = moves(to_vector(state.board, P1))[1]
    played = int(np.flatnonzero(acts == trick.action)[0])
    assert supply.why(engine, state, played, 20000, style) == 'other'  # nothing speaks against the one he plays
    quiet = next(i for i in range(len(acts)) if i not in supply.candidates(engine, to_vector(state.board, P1)))
    assert supply.why(engine, state, quiet, 20000, style) == 'no finder sees it'


def test_features_are_the_same_from_both_sides():
    for text in (ROM, SHOT_FOR_TWO, BEFORE):
        b = board(text)
        found = supply_where.features(b)
        assert len(found) == len(supply_where.FEATURES) and found == supply_where.features(-b[::-1])
    start = supply_where.features(to_vector(MakhosState().board, P1))
    assert start[0] == 16 and start[1] == start[4] == start[6] == 0
