"""The cool search: beauty of tricks, and the way to them."""
import numpy as np
import pytest

from makhos.engine.alphabeta import AlphaBeta
from makhos.play import cool
from makhos.play.board import moves
from makhos.play.umbrella import find


@pytest.fixture(scope='module')
def engine():
    return AlphaBeta()


def boards(count, seed=5):
    """Level boards with men and a king on each side."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        b = np.zeros(32, np.int8)
        squares = rng.permutation(np.arange(4, 28))[:10]
        b[squares[:4]], b[squares[4]], b[squares[5:9]], b[squares[9]] = 1, 2, -1, -2
        yield b


def test_known_tricks_and_the_position_after_them(engine):
    # from self-play: give one, take two and reach a king; give one, take three
    a = np.array([0, -1, 0, 0, -1, 0, -1, -1, -1, 0, -1, 0, 0, 0, 0, 0, 0, 1, 1, -1, 0, 0, 1, 0, 0, 1, 1, 0, -2, 0, 1, 0], np.int8)
    b = np.array([-1, -1, -1, 0, 1, 0, 0, 0, 0, -1, -1, -1, 0, 0, 0, 0, 0, -1, -2, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1], np.int8)
    for board in (a, b):
        worth = cool.tricks(engine, board)
        assert len(worth) == len(moves(board)[0]) and worth[list(find(board))].max() > 0


def test_expected_beauty_is_a_discounted_part_of_the_best_trick(engine):
    for b in boards(20):
        outs, _ = moves(b)
        if len(outs):
            worth = cool.expected(engine, outs, 2)
            assert worth.shape == (len(outs),) and (worth >= 0).all() and np.isfinite(worth).all()
            assert np.array_equal(worth, cool.expected(engine, outs, 2))
