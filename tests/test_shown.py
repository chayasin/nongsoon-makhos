import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from makhos.engine.alphabeta import AlphaBeta
from makhos.engine.rules import MakhosState
from makhos.play import styles
from makhos.play.board import to_vector
from makhos.play.shown import LEAST, NOTHING, Shown, draw

BOARD = to_vector(MakhosState().board, 1)


def shares(options, shown, n=4000):
    rng = random.Random(1)
    count = Counter(draw(options, shown, rng) for _ in range(n))
    return {k: v / n for k, v in count.items()}


def move(action, reason='shot', trick=()):
    return SimpleNamespace(action=action, reason=reason, trick=trick)


def test_the_more_beautiful_the_likelier_but_not_always():
    s = shares([(8, BOARD, 1, ()), (6, BOARD, 2, ())], Shown())
    assert s[0] > 2 * s[1] > 0.3 and 0 < s[None] < 2 * NOTHING
    assert None not in shares([(8, BOARD, 1, ())], None)  # nobody to remember


def test_what_was_shown_comes_seldom_and_comes_back():
    shown, other = Shown(), np.roll(BOARD, 1)
    shown.note(BOARD, move(1, trick=('line',)))
    assert shown.weight(BOARD, 1) == 1  # during the game itself he goes on
    names = shown.over()
    assert shown.weight(other, 7, ('line',)) == shown.weight(BOARD, 1) == pytest.approx(LEAST)  # the same line elsewhere on another board
    assert shown.weight(other, 7) == 1
    option = [(8, other, 7, ('line',))]
    assert shares(option, shown)[None] > 0.9
    for _ in range(16):
        shown.over()
    assert shares(option, shown)[0] > 0.7
    again = Shown()
    again.add(names)
    assert again.last == {n: 1 for n in names}


def test_a_game_without_a_cool_move_leaves_nothing():
    shown = Shown()
    shown.note(BOARD, move(1, 'book'))
    shown.note(BOARD, move(2, 'strongest'))
    assert shown.over() == [] and shown.games == 1 and not shown.last


def test_trickster_draws_and_never_beyond_his_limits(monkeypatch):
    engine, style = AlphaBeta(), styles.get_style('trickster')
    monkeypatch.setattr(styles, 'draw', lambda options, shown, rng: seen.append(options))
    rng = np.random.default_rng(0)
    seen, checked = [], 0
    for _ in range(40):
        state = MakhosState()
        for _ in range(60):
            legal = state.get_legal_moves()
            if state.is_game_over()[0]:
                break
            before = len(seen)
            if len(legal) > 1 and rng.random() < 0.2:
                d = styles.choose(state, style, engine, nodes=1000, shown=Shown())
                if len(seen) > before and d.score is not None and abs(d.score) < styles.DECIDED:
                    checked += 1
                    quiet = d.action not in {o[2] for o in seen[-1]}
                    assert quiet or d.drop == 0  # nothing shown: something else, or the best move
            state.make_move(legal[rng.integers(len(legal))])
        if checked > 3:
            break
    assert checked
