import numpy as np

from makhos.engine.alphabeta import BEST_NET, evaluate, evaluate_table, load_net
from makhos.engine.alphabeta import AlphaBeta


def test_the_fast_evaluation_equals_the_plain_formula():
    weights = AlphaBeta().weights
    with np.load(BEST_NET) as d:
        w1, b1, w2, b2, w3 = (d[k].astype(np.float64) for k in ('w1', 'b1', 'w2', 'b2', 'w3'))
    net, rng = load_net(), np.random.default_rng(0)
    for pieces in list(range(1, 17)) * 20:
        board = np.zeros(32, np.int8)
        board[rng.choice(32, pieces, replace=False)] = rng.choice([1, 2, -1, -2], pieces)
        x = np.concatenate([board == k for k in (1, 2, -1, -2)]).astype(float)
        extra = np.maximum(np.clip(x @ w1 + b1, 0, 1) @ w2 + b2, 0) @ w3
        assert abs(evaluate(board, weights, net) - evaluate_table(board, weights) - 100 * extra) < 0.51
