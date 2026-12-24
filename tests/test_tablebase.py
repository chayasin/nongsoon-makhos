"""Checks the endgame tablebase against the reference rules in engine/makhos.py."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine import tablebase as tb
from engine.makhos import P1, P2
from rl_env.makhos_env import MakhosEnv


def env_from(vec, player):
    """Environment whose perspective board equals vec with the given side to move."""
    env = MakhosEnv()
    board = [[0] * 8 for _ in range(8)]
    for i, p in enumerate(vec):
        r, c = env.idx_to_coord(i)
        if player == P1:
            board[r][c] = int(p)
        else:
            board[7 - r][7 - c] = -int(p)
    env.state.board = board
    env.state.current_player = player
    env.state.state_history = {}
    return env


def engine_children(vec, player):
    env = env_from(vec, player)
    children = set()
    for move in env.state.get_legal_moves():
        state = env.state.clone()
        state.make_move(move)
        child = MakhosEnv()
        child.state = state
        children.add(tuple(int(x) for x in child._get_perspective_board()))
    return children


def solver_children(vec):
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    n = tb.generate(vec, out, acts)
    return {tuple(int(-x) for x in out[i][::-1]) for i in range(n)}


def random_boards(rng, count, pieces):
    while count:
        vec = np.zeros(32, np.int8)
        n = rng.integers(pieces[0], pieces[1] + 1)
        vec[rng.choice(32, n, replace=False)] = rng.choice([1, 2, -1, -2], n)
        if tb.is_legal_position(vec):
            count -= 1
            yield vec


def test_move_generator_matches_engine():
    rng = np.random.default_rng(0)
    for vec in random_boards(rng, 1500, (2, 16)):
        for player in (P1, P2):
            assert engine_children(vec, player) == solver_children(vec), vec


@pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason="run python -m engine.tablebase")
def test_values_are_consistent_with_engine_moves():
    table = tb.load()
    rng = np.random.default_rng(1)
    for vec in random_boards(rng, 3000, (2, tb.MAX_PIECES)):
        value = int(table[tb.index_of(vec, False)])
        kids = [int(table[tb.index_of(np.array(c, np.int8), False)]) if max(c) > 0 else -1
                for c in engine_children(vec, P1)]
        losses = [-k - 1 for k in kids if k < 0]
        if losses:
            expected = min(losses) + 1
        elif any(k == 0 for k in kids):
            expected = 0
        else:
            expected = -(max(kids, default=-1) + 1 + 1)
        assert value == expected, vec


def test_index_round_trip():
    board = np.zeros(32, np.int8)
    for vec in random_boards(np.random.default_rng(2), 2000, (2, tb.MAX_PIECES)):
        tb.decode(tb.index_of(vec, False), board)
        assert (board == vec).all()
