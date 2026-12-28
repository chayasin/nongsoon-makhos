"""Trickster as people meet him, with chance: he may choose between tricks, but never beyond his limits."""
import os
import random
from collections import Counter

import pytest

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import DECIDED, AlphaBeta
from makhos.engine.rules import P1, MakhosState
from makhos.play import styles
from makhos.play.board import to_vector
from makhos.play.shown import COOL, Shown
from tests.test_chains import FOUR
from tests.test_styles import AHEAD, WINNING_SHOT, position
from tests.test_styles_flair import ROM, SHOT_FOR_TWO
from tests.test_umbrella import GRAND_FINALE

pytestmark = pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason='needs the endgame table')
SEEDS = 20
COSTLY = "...x...x x.....x. .x.x.... ........ ...o.... ....o... .o.....o ..o.o.o."  # a sacrifice here costs a third of his winning chance: close to the limit


@pytest.fixture(scope='module')
def engine():
    return AlphaBeta()


def within_limits(d, best, style):
    if d.score >= best:
        return True
    if d.reason == 'steering':
        return styles._may_steer(d.score, best, style)
    if d.reason in COOL:
        return styles._allowed(d.score, best, style)
    return best - d.score <= style.variety


@pytest.mark.parametrize('name, board', [('winning shot', WINNING_SHOT), ('ahead', AHEAD), ('shot for two', SHOT_FOR_TWO), ('ร่ม', ROM),
                                         ('grand finale', GRAND_FINALE), ('four in a row', FOUR), ('ahead, not won', COSTLY)])
def test_every_choice_is_within_his_limits_and_a_win_stays_a_win(engine, name, board):
    state, style = position(board.replace(' ', '\n')), styles.get_style('trickster')
    assert style.chance  # what this test is about
    proven = engine.search(to_vector(state.board, P1), max_nodes=100000)[1] > DECIDED
    reasons, wins = Counter(), {}
    for seed in range(SEEDS):
        d = styles.choose(state, style, engine, 20000, rng=random.Random(seed), shown=Shown())
        best = d.score + d.drop
        assert within_limits(d, best, style), (seed, d.reason, d.score, best)
        if proven or best > DECIDED:  # also when his own, shorter look did not see that it is won
            if d.action not in wins:  # asked again with a longer search, from the other side
                wins[d.action] = d.state.is_game_over()[0] or -engine.search(to_vector(d.state.board, d.state.current_player), max_nodes=200000)[1] > DECIDED
            assert wins[d.action] and (d.score > DECIDED or best <= DECIDED), (seed, d.reason, d.score, best)
        reasons[d.reason] += 1
    print(name, 'proven' if proven else 'open', dict(reasons))
    assert sum(reasons[r] for r in COOL) >= SEEDS // 4, reasons  # and he does show them
