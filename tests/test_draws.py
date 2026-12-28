"""A draw that is worth less than nothing (`draw` in the engines, `contempt` in styles.choose)."""
import os
import random

import numpy as np
import pytest

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import DECIDED, AlphaBeta, hash_board, outlook
from makhos.engine.rules import MakhosState
from makhos.engine.rust import RustEngine, native_engine
from makhos.play.board import Earlier, moves, play, to_vector
from makhos.play.styles import CONTEMPT, _shown, choose, dislike_of_draws

pytestmark = pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason='needs the endgame table')
C = 30


@pytest.fixture(scope='module', params=['python', 'program'])
def engine(request):
    if request.param == 'python':
        return AlphaBeta()
    if not native_engine():
        pytest.skip('needs the native engine')
    return RustEngine(native=True, six=False)


def positions(pieces, count, seed=0, choices=3):
    """States of random games with this many pieces left and at least this many moves."""
    rng, found = random.Random(seed), []
    while len(found) < count:
        state = MakhosState()
        while not state.is_game_over()[0]:
            board = to_vector(state.board, state.current_player)
            outs = moves(board)[0]
            if np.count_nonzero(board) == pieces and len(outs) >= choices:
                found.append(state)
                break
            state = play(state, outs[rng.randrange(len(outs))])[1]
    return found


def by_hand(engine, board, depth, ply, draw):
    """Plain minimax down to the endgame table, for positions with few pieces: the truth about signs."""
    if (board > 0).sum() == 0:
        return -1000 + ply
    if ply and np.count_nonzero(board) <= 5:
        v = tb.probe(engine.table, board)
        if v == 0:
            return draw
        return (1000 - ply) * np.sign(v)
    outs = moves(board)[0]
    if len(outs) == 0:
        return -1000 + ply
    if depth == 0:
        return None
    scores = [by_hand(engine, -o[::-1], depth - 1, ply + 1, -draw) for o in outs]
    return None if None in scores else max(-s for s in scores)


def test_the_sign_is_right_at_every_depth(engine):
    """Positions that are drawn after one, two or three half-moves whatever else happens."""
    seen = set()
    for state in positions(6, 900, choices=1):
        board = to_vector(state.board, state.current_player)
        for depth in (1, 2, 3):
            truth = by_hand(engine, board, depth, 0, -C)
            if truth is None:
                continue
            for draw in (-C, 0, C):
                engine.reset()
                action, score, *_ = engine.search(board, max_nodes=20000, draw=draw)
                truth = by_hand(engine, board, depth, 0, draw)
                assert score == draw if truth == draw else np.sign(score) == np.sign(truth) and abs(score) > DECIDED
                scores = engine.analyse(board, max_nodes=20000, draw=draw)[1]
                assert max(scores) == score or abs(score) > DECIDED
            seen.add((depth, abs(truth) < 900))
            break
    assert {(1, True), (2, True)} <= seen


def test_a_repetition_has_the_value_of_a_draw(engine):
    """Every position that we can reach has occurred, so whatever we do is a draw; or all but the last one, which is then played if a draw is bad enough."""
    board = np.zeros(32, np.int8)  # kings alone, three each: after a man's move nothing earlier can come back, and the program does not look for it
    board[[0, 1, 2]], board[[29, 30, 31]] = -2, 2
    outs, acts = moves(board)
    assert len(outs) > 2 and all(np.count_nonzero(o) == 6 for o in outs)

    def past(reached):
        rows = np.array([row for out in reached for row in (np.ones(32, np.int8), -out[::-1])], np.int8)  # ours and theirs by turns, theirs last
        found = np.array([hash_board(r) for r in rows], np.int64).view(Earlier)
        found.boards = rows
        return found
    for draw in (0, -C, C):
        engine.reset()
        assert engine.search(board, max_nodes=5000, previous=past(outs), draw=draw)[1] == draw
        assert set(engine.analyse(board, max_nodes=5000, previous=past(outs), draw=draw)[1]) == {draw}
    for draw, leaves in ((-300, True), (300, False)):
        engine.reset()
        assert (engine.search(board, max_nodes=5000, previous=past(outs[:-1]), draw=draw)[0] == acts[-1]) == leaves


def test_kept_searches_know_what_a_draw_was_worth(engine):
    """The answer after a search with another value, without a reset between them, is that of an empty memory."""
    for state in positions(7, 12, seed=1):
        board = to_vector(state.board, state.current_player)
        fresh = {}
        for draw in (0, -C, C):
            engine.reset()
            fresh[draw] = engine.search(board, max_nodes=10 ** 7, max_depth=6, draw=draw)[:3]
        for first, then in ((0, -C), (-C, 0), (-C, C), (C, -C)):
            engine.reset()
            engine.search(board, max_nodes=10 ** 7, max_depth=6, draw=first)
            assert engine.search(board, max_nodes=10 ** 7, max_depth=6, draw=then)[:3] == fresh[then]


def test_python_and_the_program_agree():
    if not native_engine():
        pytest.skip('needs the native engine')
    a, b = AlphaBeta(), RustEngine(native=True, six=False)
    for state in positions(6, 25, seed=2):
        board = to_vector(state.board, state.current_player)
        for draw in (0, -C):
            for e in (a, b):
                e.reset()
            x, y = (e.search(board, max_nodes=10 ** 7, max_depth=5, draw=draw) for e in (a, b))
            assert (x[1] == draw) == (y[1] == draw) and abs(x[1] - y[1]) <= 8  # the weights are rounded differently


def test_the_shown_score_of_a_draw_is_0_and_nothing_changes_without_contempt(engine):
    drawn = 0
    for state in positions(6, 40, seed=4) + positions(12, 4, seed=5):
        plain = choose(state, 'master', engine, nodes=5000)
        same = choose(state, 'master', engine, nodes=5000, contempt=0)
        assert (plain.action, plain.score, plain.depth, plain.reason) == (same.action, same.score, same.depth, same.reason)
        for style in ('master', 'trickster'):
            d = choose(state, style, engine, nodes=5000, rng=random.Random(0), contempt=C)
            assert d.score != -C
            drawn += d.score == 0
            if plain.score is not None and abs(plain.score) > DECIDED and style == 'master':
                assert abs(d.score) > DECIDED and (d.score > 0) == (plain.score > 0)  # as won or lost as before; the way there may differ in length
    assert drawn


def test_only_a_draw_has_the_value_of_a_draw():
    assert outlook(12, 0) == 12 and outlook(-5000, -C) == -5000
    assert all(outlook(s, d) != d for s in range(-90, 90) for d in (-C, C))
    for score in (-300, -40, 0, 7, 60):
        assert abs(_shown(outlook(score, -C), C) - score) <= 5
    assert _shown(-C, C) == 0 and _shown(DECIDED + 9, C) == DECIDED + 9


def test_less_against_stronger_opponents():
    values = [dislike_of_draws(1600, r) for r in (1200, 1400, 1600, 1800)]
    assert values == sorted(values, reverse=True) and values[0] == CONTEMPT[-1][1] and values[-1] <= 0
    assert dislike_of_draws(None, 1200) == dislike_of_draws(1600, None) == 0
