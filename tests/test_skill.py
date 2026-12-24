import os
import random
import sys

import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine import tablebase as tb
from engine.alphabeta import AlphaBeta
from engine.makhos import P2, MakhosState
from play import skill
from play.styles import choose

pytestmark = pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason='needs the endgame table')


def game(engine, pick, plies=14):
    past, state = [MakhosState()], MakhosState()
    for _ in range(plies):
        if state.current_player == P2:
            state = pick(state)
        else:
            state = choose(state, 'master', engine, 3000).state
        past.append(state)
        if state.is_game_over()[0]:
            break
    return past


def test_a_careless_player_gets_more_chances_than_a_strong_one():
    engine, rng = AlphaBeta(), random.Random(3)

    def careless(state):
        new = state.clone()
        new.make_move(rng.choice(state.get_legal_moves()))
        return new
    strong = skill.mistakes(engine, game(engine, lambda s: choose(s, 'master', engine, 20000).state), P2)
    weak = skill.mistakes(engine, game(engine, careless), P2)
    assert strong < 0.03 < weak
    assert skill.target(weak) < 0 < skill.target(strong)


def test_nothing_is_assumed_at_the_start():
    assert skill.mistakes(None, [MakhosState()], P2) is None and skill.target(None) == 0
