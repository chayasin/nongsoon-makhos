"""
Measure a network with MCTS against the independent alpha-beta engine.

    python scripts/benchmark.py models/makhos_iter_171.pt --sims 40 --nodes 20000
"""
import argparse
import concurrent.futures
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine import tablebase as tb
from engine.alphabeta import AlphaBeta, hash_board
from models.loader import load_model
from scripts.evaluate import random_opening
from train import curriculum
from train.mcts import MCTS

_ab = None


def play(job):
    """Score for the network (1, 0.5, 0), and the thinking time and moves of each side."""
    global _ab
    path, board, net_side, sims, nodes = job
    torch.set_num_threads(1)
    if _ab is None:
        _ab = AlphaBeta()
        _ab.search(board, max_nodes=10)  # compile before timing
    _ab.reset()
    model, table = load_model(path), tb.load()
    env, seen = curriculum.env_from_board(board), []
    spent, moves, depths = [0.0, 0.0], [0, 0], []
    winner = 0
    for _ in range(150):
        view = env._get_perspective_board()
        exact = tb.probe(table, view)
        if exact is not None:
            winner = exact * env.state.current_player
            break
        over, winner = env.state.is_game_over()
        if over:
            break
        start, net = time.perf_counter(), env.state.current_player == net_side
        if net:
            probs = MCTS(env, model, num_simulations=sims, temperature=0, tablebase=table).get_action_prob(env)
            action = int(np.argmax(probs))
        else:
            action, _, depth, _ = _ab.search(view, max_nodes=nodes, previous=seen)
            depths.append(depth)
        spent[net] += time.perf_counter() - start
        moves[net] += 1
        seen.append(hash_board(view))
        env.step(int(action))
        winner = 0
    return (winner * net_side + 1) / 2, spent, moves, depths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--sims', type=int, default=40)
    ap.add_argument('--nodes', type=int, default=20000)
    ap.add_argument('--pairs', type=int, default=20)
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()
    random.seed(1)
    rng = np.random.default_rng(1)
    book = curriculum.load_midgame_book()
    starts = [random_opening(rng) for _ in range(args.pairs)] + curriculum.sample_midgame_envs(book, args.pairs)
    jobs = [(args.model, e._get_perspective_board(), side, args.sims, args.nodes) for e in starts for side in (1, -1)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(play, jobs))
    scores = np.array([r[0] for r in results])
    ab_time, net_time = np.sum([r[1] for r in results], 0) / np.sum([r[2] for r in results], 0)
    print(f"{os.path.basename(args.model)} @{args.sims} sims vs alpha-beta @{args.nodes} nodes "
          f"(mean depth {np.mean(sum((r[3] for r in results), [])):.1f})")
    for phase, s in (('opening', scores[:2 * args.pairs]), ('middle game', scores[2 * args.pairs:])):
        pairs = s.reshape(-1, 2).mean(1)
        print(f"  {phase}: network +{(s == 1).sum()} ={(s == .5).sum()} -{(s == 0).sum()} | score {s.mean():.1%} "
              f"± {1.96 * pairs.std(ddof=1) / math.sqrt(len(pairs)):.1%}")
    print(f"  time per move: network {net_time * 1000:.0f} ms, alpha-beta {ab_time * 1000:.0f} ms")
