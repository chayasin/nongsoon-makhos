import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from play.board import moves
from train.backward import earlier


def test_every_step_back_can_be_played_forward():
    rng, steps = np.random.default_rng(0), 0
    for _ in range(300):
        board = np.zeros(32, np.int8)
        squares = rng.permutation(32)[:10]
        for s in squares[:5]:
            board[s] = 2 if s < 4 or rng.random() < 0.2 else 1
        for s in squares[5:]:
            board[s] = -2 if s >= 28 or rng.random() < 0.2 else -1
        before = earlier(board, rng)
        if before is None:
            continue
        steps += 1
        assert any((-out[::-1] == board).all() for out in moves(before)[0])
        assert np.count_nonzero(before) == np.count_nonzero(board)  # quiet move
    assert steps > 100
