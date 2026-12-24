"""Checks the batched search and self-play against engine/makhos.py and train/mcts.py."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import train.mcts as old
from engine import tablebase as tb
from engine.makhos import P1, P2, MakhosState
from models.net import MakhosNet
from rl_env.makhos_env import MakhosEnv
from train import fast_search as fs
from train import fast_selfplay as sp

needs_table = pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason="run python -m engine.tablebase")


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    return MakhosNet().eval()


def env_from(vec, player=P1):
    env = MakhosEnv()
    board = [[0] * 8 for _ in range(8)]
    for i, p in enumerate(vec):
        r, c = env.idx_to_coord(i)
        if player == P1:
            board[r][c] = int(p)
        else:
            board[7 - r][7 - c] = -int(p)
    env.state = MakhosState(board, player)
    return env


def random_board(rng, low, high, kings=0.5):
    while True:
        vec = np.zeros(32, np.int8)
        n = rng.integers(low, high + 1)
        vec[rng.choice(32, n, replace=False)] = rng.choice([1, 2, -1, -2], n, p=np.array(
            [1 - kings, kings, 1 - kings, kings]) / 2)
        if tb.is_legal_position(vec):
            return vec


def played_env(rng, plies, low=4, high=14, kings=0.5):
    """A position reached by random moves, so it has a real clock and history."""
    while True:
        env = env_from(random_board(rng, low, high, kings), rng.choice([P1, P2]))
        for _ in range(plies):
            if env.state.is_game_over()[0]:
                break
            env.step(int(rng.choice(np.flatnonzero(env.get_legal_action_mask()))))
        if not env.state.is_game_over()[0]:
            return env


def judge(boards, clocks, hist):
    over, result = np.zeros(len(boards), np.bool_), np.zeros(len(boards), np.int64)
    fs._judge(boards, clocks, hist, fs.NO_TABLE, over, result)
    return over, result


def test_random_games_match_engine():
    """Every ply: legal actions, board after the move, clock, end of game and winner."""
    rng = np.random.default_rng(0)
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    reasons = {'clock': 0, 'repetition': 0, 'win': 0}
    for g in range(150):
        env = MakhosEnv() if g % 3 == 0 else env_from(random_board(rng, 3, 16), rng.choice([P1, P2]))
        if g % 5 == 4:  # start late, or random play never gets to 50 plies
            env = env_from(random_board(rng, 2, 5, kings=1), rng.choice([P1, P2]))
            env.state.moves_without_capture = 46
        boards, players, clocks, hist = sp.positions_from_envs([env])
        while True:
            over, winner = env.state.is_game_over()
            finished, result = judge(boards, clocks, hist)
            assert finished[0] == over
            again = sp.positions_from_envs([env])  # rebuilt from the engine's own history
            assert judge(again[0], again[2], again[3])[0][0] == over
            if over:
                assert result[0] * players[0] == winner
                reasons['clock' if clocks[0] >= 50 else 'win' if winner else 'repetition'] += 1
                break
            legal = np.flatnonzero(env.get_legal_action_mask())
            assert (acts[:fs._unique_actions(boards[0], out, acts)] == legal).all()
            if g % 5 == 4:  # long king slides reset the engine's clock, see LONG_SLIDE_RESETS
                short = [a for a in legal if abs(a // 128 - a % 32 // 4) == 1]
                legal = np.array(short or legal)
            # half of the games shuffle kings back and forth to reach repetitions
            action = int(legal[0] if g % 2 and rng.random() < 0.8 else rng.choice(legal))
            env.step(action)
            assert fs._step(boards, players, clocks, hist, np.array([action]))
            assert (boards[0] == env._get_perspective_board()).all()
            assert players[0] == env.state.current_player and clocks[0] == env.state.moves_without_capture
    assert min(reasons.values()) > 0, reasons


def test_shared_source_and_target_captures_match_engine():
    """Boards where one action has several capture routes, for both players."""
    rng = np.random.default_rng(1)
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    found = 0
    while found < 40:
        vec = random_board(rng, 6, 14, kings=0.7)
        n = tb.generate(vec, out, acts)
        double = [a for a in set(acts[:n]) if len({out[i].tobytes() for i in range(n) if acts[i] == a}) > 1]
        for action in double:
            found += 1
            for player in (P1, P2):
                env = env_from(vec, player)
                boards, players, clocks, hist = sp.positions_from_envs([env])
                env.step(int(action))
                fs._step(boards, players, clocks, hist, np.array([action]))
                assert (boards[0] == env._get_perspective_board()).all()


def old_search(env, model, sims, table):
    """Root visits and mean values of train/mcts.py without noise."""
    nodes = []

    class Node(old.MCTSNode):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            nodes.append(self)

    original, old.MCTSNode = old.MCTSNode, Node
    try:
        old.MCTS(env, model, num_simulations=sims, temperature=0, tablebase=table).get_action_prob(env)
    finally:
        old.MCTSNode = original
    visits, values = np.zeros(1024), np.zeros(1024)
    for a, child in nodes[0].children.items():
        visits[a], values[a] = child.N, child.Q
    return visits, values


@pytest.mark.parametrize('use_table', [False, pytest.param(True, marks=needs_table)])
def test_search_equals_old_mcts(model, use_table):
    rng = np.random.default_rng(2)
    envs = [played_env(rng, int(rng.integers(0, 45)), 5 if use_table else 3, 12, 0.7) for _ in range(40)]
    table = tb.load() if use_table else None
    boards, players, clocks, hist = sp.positions_from_envs(envs)
    visits, values = fs.search(fs.network_evaluator(model, 'cpu'), boards, 60, table=table,
                               players=players, clocks=clocks, hist=hist)
    same = 0
    for g, env in enumerate(envs):
        n, q = old_search(env, model, 60, table)
        assert visits[g].sum() == n.sum() == 59
        if (visits[g] == n).all():
            same += 1
            assert np.allclose(values[g], q, atol=1e-4)
    assert same >= 38  # single against batched network rounding may flip an exact tie


def test_search_handles_finished_roots_storage_growth_and_noise(model):
    evaluate = fs.network_evaluator(model, 'cpu')
    lost = np.zeros(32, np.int8)
    lost[5] = -1
    kings = np.zeros(32, np.int8)
    kings[[28, 29, 30, 31, 13, 18]] = 2
    kings[[0, 3]] = -1, -2
    visits, _ = fs.search(evaluate, np.stack([lost, kings]), 300, noise=0.25, rng=np.random.default_rng(0))
    assert visits[0].sum() == 0 and visits[1].sum() == 299
    again, _ = fs.search(evaluate, np.stack([lost, kings]), 300, noise=0.25, rng=np.random.default_rng(0))
    other, _ = fs.search(evaluate, np.stack([lost, kings]), 300, noise=0.25, rng=np.random.default_rng(1))
    assert (visits == again).all() and (visits != other).any()

    small, fs._allocate = fs._allocate, lambda games, sims: _tight(small(games, sims))
    try:
        grown, _ = fs.search(evaluate, np.stack([lost, kings]), 300, noise=0.25, rng=np.random.default_rng(0))
    finally:
        fs._allocate = small
    assert (grown == visits).all()


def _tight(tree):
    names = ('act', 'prior', 'edge_visits', 'edge_sum', 'child')
    return tree._replace(**{k: getattr(tree, k)[:, :tb.MAX_MOVES + 60].copy() for k in names})


def test_play_games_replays_in_engine(model):
    """Every recorded position, policy and value must fit a legal game with the right winner."""
    rng = np.random.default_rng(3)
    envs = [played_env(rng, 6, 5, 10) for _ in range(12)] + [MakhosEnv() for _ in range(4)]
    boards = [e._get_perspective_board() for e in envs]
    stats = {}
    states, policies, values = sp.play_games(fs.network_evaluator(model, 'cpu'), envs, 8, batch=5,
                                             rng=np.random.default_rng(0), stats=stats)
    assert states.dtype == np.int8 and policies.dtype == values.dtype == np.float32
    assert np.allclose(policies.sum(1), 1, atol=1e-5)
    for g, env in enumerate(envs):
        rows = np.flatnonzero(stats['game'] == g)
        assert len(rows) == (0 if np.isnan(stats['winner'][g]) else stats['length'][g])
        assert (boards[g] == env._get_perspective_board()).all()
        for i, row in enumerate(rows):
            player = env.state.current_player
            assert (states[row] == env._get_perspective_board()).all()
            assert not policies[row][~env.get_legal_action_mask()].any()
            assert values[row] == stats['winner'][g] * player
            following = [a for a in np.flatnonzero(policies[row])]
            if i + 1 < len(rows):
                following = [a for a in following if (_after(env, a) == states[rows[i + 1]]).all()]
            else:
                following = [a for a in following if _result(env, a) == (True, stats['winner'][g])]
            assert following
            env.step(int(following[0]))


def _after(env, action):
    copy = MakhosEnv()
    copy.state = env.state.clone()
    copy.step(int(action))
    return copy._get_perspective_board()


def _result(env, action):
    copy = MakhosEnv()
    copy.state = env.state.clone()
    copy.step(int(action))
    return copy.state.is_game_over()


def test_unfinished_games_are_not_draws(model):
    evaluate = fs.network_evaluator(model, 'cpu')
    states, _, values = sp.play_games(evaluate, 3, 4, max_turns=5)
    assert len(states) == len(values) == 0
    states, policies, values = sp.play_games(evaluate, 3, 4, max_turns=5, unfinished='nan')
    assert len(states) == len(policies) == 15 and np.isnan(values).all()


@needs_table
def test_table_ends_games_with_exact_result(model):
    rng = np.random.default_rng(4)
    table, stats = tb.load(), {}
    boards = np.stack([random_board(rng, 2, 4) for _ in range(30)])
    states, _, _ = sp.play_games(fs.network_evaluator(model, 'cpu'), boards, 4, table=table, stats=stats)
    assert len(states) == 0
    assert list(stats['winner']) == [tb.probe(table, b) for b in boards]
