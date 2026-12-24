import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine import tablebase as tb
from engine.alphabeta import AlphaBeta, WIN, hash_board
from rl_env.makhos_env import MakhosEnv
from tests.test_tablebase import random_boards


def test_keeps_exact_endgame_results():
    table, ab = tb.load(), AlphaBeta()
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    checked = 0
    for vec in random_boards(np.random.default_rng(3), 1500, (2, tb.MAX_PIECES)):
        value = table[tb.index_of(vec, False)]
        if value == -1:
            continue
        action, score, _, _ = ab.search(vec, max_nodes=20000)
        n = tb.generate(vec, out, acts)
        results = [-int(np.sign(tb.child_value(table, out[i]))) for i in range(n) if acts[i] == action]
        assert np.sign(value) in results, vec
        if value > 0:
            assert score == WIN - value, vec
        checked += 1
    assert checked > 1000


def test_full_games_are_legal():
    ab, rng = AlphaBeta(), np.random.default_rng(4)
    for _ in range(10):
        env, done, plies, seen = MakhosEnv(), False, 0, []
        while not done and plies < 200:
            board = env._get_perspective_board()
            if plies % 2:
                action = ab.search(board, max_nodes=3000, previous=seen)[0]
            else:
                action = rng.choice(np.flatnonzero(env.get_legal_action_mask()))
            seen.append(hash_board(board))
            _, _, done, _, info = env.step(int(action))
            assert 'error' not in info
            plies += 1
        assert done and env.state.is_game_over()[1] == -1  # beats a random mover every time


def test_analyse_agrees_with_search():
    """At equal fixed depth, the best analysed move scores the same as the search result."""
    from engine.alphabeta import DECIDED
    for vec in random_boards(np.random.default_rng(5), 150, (6, 10)):
        a, b = AlphaBeta(), AlphaBeta()
        if tb.generate(vec, a.outs[0], a.acts[0]) < 2:  # single replies extend the depth
            continue
        score = a.search(vec, max_nodes=10 ** 7, max_depth=1)[1]
        actions, scores, depth, _ = b.analyse(vec, max_nodes=10 ** 7, max_depth=1)
        assert depth == 1 and scores.max() == score, vec
