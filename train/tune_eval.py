"""
Learn the alpha-beta evaluation table from the engine's own games.

    python -m train.tune_eval games --minutes 4     adds games to data/eval_games/
    python -m train.tune_eval fit                   writes data/eval_weights.npy
    python -m train.tune_eval match --pairs 200     new weights against the engine's current best
"""
import argparse
import concurrent.futures
import glob
import math
import os
import time

import numpy as np

from engine import tablebase as tb
from engine.alphabeta import AlphaBeta, empty_net, hand_weights, hash_board

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
GAMES, WEIGHTS = os.path.join(ROOT, 'eval_games'), os.path.join(ROOT, 'eval_weights.npy')


def random_start(rng, plies):
    from rl_env.makhos_env import MakhosEnv
    env = MakhosEnv()
    for _ in range(plies):
        env.step(int(rng.choice(np.flatnonzero(env.get_legal_action_mask()))))
    return env


def play(engines, env, nodes):
    """engines: {1: AlphaBeta, -1: AlphaBeta}. Returns (winner, or None if unfinished; quiet boards; players)."""
    boards, players, seen = [], [], []
    for _ in range(200):
        view, player = env._get_perspective_board(), env.state.current_player
        exact = tb.probe(engines[1].table, view)
        if exact is not None:
            return exact * player, boards, players
        over, winner = env.state.is_game_over()
        if over:
            return winner, boards, players
        moves = env.state.get_legal_moves()
        if abs(moves[0][0][0] - moves[0][1][0]) == 1:  # men and kings alike: first step decides if quiet
            boards.append(view)
            players.append(player)
        action = engines[player].search(view, max_nodes=nodes, previous=seen)[0]
        seen.append(hash_board(view))
        env.step(int(action))
    return None, boards, players


def games_worker(job):
    seed, seconds, nodes = job
    rng, engine = np.random.default_rng(seed), AlphaBeta(net=empty_net())
    boards, results, ids, game = [], [], [], 0
    end = time.time() + seconds
    while time.time() < end:
        engine.reset()
        winner, bs, ps = play({1: engine, -1: engine}, random_start(rng, rng.integers(4, 11)), nodes)
        if winner is None:
            continue
        boards += bs
        results += [winner * p for p in ps]
        ids += [game] * len(bs)
        game += 1
    os.makedirs(GAMES, exist_ok=True)
    np.savez_compressed(os.path.join(GAMES, f'{seed}.npz'), boards=np.array(boards, np.int8),
                        results=np.array(results, np.int8), games=np.array(ids))
    return game, len(boards)


def features(boards):
    """Rows of the linear evaluation, in the order of weights.ravel()."""
    flipped = -boards[:, ::-1]
    diff = np.concatenate([(boards == p).astype(np.float32) - (flipped == p) for p in (1, 2)], axis=1)
    full = (np.count_nonzero(boards, axis=1) / 16)[:, None].astype(np.float32)
    return np.concatenate([diff * full, diff * (1 - full)], axis=1)


def fit(decay=2e-6):
    import torch
    boards, results, held = [], [], []
    for path in sorted(glob.glob(os.path.join(GAMES, '*.npz'))):
        d = np.load(path)
        boards.append(d['boards'])
        results.append(d['results'])
        held.append(d['games'] % 10 == 0)  # whole games are held out
    boards, held = np.concatenate(boards), np.concatenate(held)
    y = torch.tensor((np.concatenate(results) + 1) / 2, dtype=torch.float32)
    x = torch.from_numpy(features(boards))
    start = torch.from_numpy(hand_weights().ravel())
    train, test = torch.from_numpy(~held), torch.from_numpy(held)
    loss = torch.nn.functional.binary_cross_entropy_with_logits
    # first the scale that turns the hand-written score into a win chance, then the weights
    scale = min(np.geomspace(1e-3, 3e-2, 60), key=lambda k: loss(k * (x[train] @ start), y[train]).item())
    w = start.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w], max_iter=300, line_search_fn='strong_wolfe')

    def step():
        opt.zero_grad()
        value = loss(scale * (x[train] @ w), y[train]) + decay * ((w - start) ** 2).mean()
        value.backward()
        return value

    opt.step(step)
    w = w.detach()
    print(f"{len(boards):,} positions, held-out loss: hand-written {loss(scale * (x[test] @ start), y[test]):.4f}, "
          f"learned {loss(scale * (x[test] @ w), y[test]):.4f}")
    np.save(WEIGHTS, w.numpy().reshape(2, 2, 32))
    np.set_printoptions(precision=0, suppress=True, linewidth=120)
    for name, table in zip(('man, full board', 'king, full board', 'man, empty board', 'king, empty board'), w.numpy().reshape(4, 8, 4)):
        print(name, '\n', table)


def match_worker(job):
    seed, pairs, nodes = job
    rng, new, old = np.random.default_rng(seed), AlphaBeta(np.load(tb.TABLE_PATH), np.load(WEIGHTS), empty_net()), AlphaBeta(net=empty_net())
    scores = []
    for _ in range(pairs):
        plies, start = rng.integers(4, 9), rng.integers(2 ** 31)
        for side in (1, -1):
            new.reset()
            old.reset()
            winner, _, _ = play({side: new, -side: old}, random_start(np.random.default_rng(start), plies), nodes)
            scores.append(((winner or 0) * side + 1) / 2)
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['games', 'fit', 'match'])
    ap.add_argument('--minutes', type=float, default=4)
    ap.add_argument('--nodes', type=int, default=2000)
    ap.add_argument('--pairs', type=int, default=200)
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()
    if args.step == 'fit':
        fit()
    else:
        seeds = [int(time.time()) * 10 + i for i in range(args.workers)]
        with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
            if args.step == 'games':
                done = list(pool.map(games_worker, [(s, args.minutes * 60, args.nodes) for s in seeds]))
                print(f"{sum(d[0] for d in done):,} games, {sum(d[1] for d in done):,} quiet positions")
            else:
                each = math.ceil(args.pairs / args.workers)
                s = np.concatenate(list(pool.map(match_worker, [(s, each, args.nodes) for s in seeds])))
                margin = 1.96 * s.reshape(-1, 2).mean(1).std(ddof=1) / math.sqrt(len(s) / 2)
                print(f"learned weights @{args.nodes} nodes: +{(s == 1).sum()} ={(s == .5).sum()} -{(s == 0).sum()}"
                      f" | score {s.mean():.1%} ± {margin:.1%}")
