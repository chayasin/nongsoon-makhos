"""
Compare two checkpoints head to head, from openings and from middle-game boards.

    python scripts/evaluate.py models/makhos_iter_162.pt models/makhos_iter_167.pt

Every starting position is played twice with colours swapped. Neither side uses the tablebase
to choose moves; it only settles the result once a covered endgame is reached.
"""
import argparse
import concurrent.futures
import math
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine import tablebase as tb
from models.net import MakhosNet
from rl_env.makhos_env import MakhosEnv
from train import curriculum
from train.mcts import MCTS


def load_model(path):
    model = MakhosNet()
    model.load_state_dict(torch.load(path, map_location='cpu'))
    return model.eval()


def random_opening(rng, plies=6):
    env = MakhosEnv()
    for _ in range(plies):
        env.step(int(rng.choice(np.flatnonzero(env.get_legal_action_mask()))))
    return env


def play(job):
    """Return the score for the new model: 1 win, 0.5 draw, 0 loss."""
    old, new, board, new_side, sims = job
    torch.set_num_threads(1)
    models = {new_side: load_model(new), -new_side: load_model(old)}
    table = tb.load()
    env = curriculum.env_from_board(board)
    for _ in range(120):
        exact = tb.probe(table, env._get_perspective_board())
        if exact is not None:
            winner = exact * env.state.current_player
            break
        over, winner = env.state.is_game_over()
        if over:
            break
        search = MCTS(env, models[env.state.current_player], num_simulations=sims, temperature=0)
        env.step(int(np.argmax(search.get_action_prob(env))))
    else:
        winner = 0
    return (winner * new_side + 1) / 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('old')
    ap.add_argument('new')
    ap.add_argument('--pairs', type=int, default=50, help='starting positions per phase')
    ap.add_argument('--sims', type=int, default=40)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    random.seed(0)
    rng = np.random.default_rng(0)
    book = curriculum.load_midgame_book()
    starts = {'opening': [random_opening(rng) for _ in range(args.pairs)],
              'middle game': curriculum.sample_midgame_envs(book, args.pairs)}

    table = tb.load()
    for path in (args.old, args.new):
        print(os.path.basename(path), 'endgame:', curriculum.endgame_accuracy(load_model(path), table))

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for phase, envs in starts.items():
            jobs = [(args.old, args.new, e._get_perspective_board(), side, args.sims)
                    for e in envs for side in (1, -1)]
            scores = np.array(list(pool.map(play, jobs)))
            pairs = scores.reshape(-1, 2).mean(1)  # colour-swapped games are not independent
            margin = 1.96 * pairs.std(ddof=1) / math.sqrt(len(pairs))
            print(f"{phase}: new model +{(scores == 1).sum()} ={(scores == .5).sum()} -{(scores == 0).sum()}"
                  f" | score {scores.mean():.1%} ± {margin:.1%}", flush=True)
