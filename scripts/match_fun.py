"""
How much of a chance does a style leave its opponent?

    python scripts/match_fun.py --styles trickster risky rival --player-nodes 300 3000 --seconds 60

The player is Master with few nodes, which only stands in for people. Every style plays the same starting positions,
each with both colours, and only positions that are about level: random openings can be lost from the start.
"""
import argparse
import concurrent.futures
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


LEVEL = 25  # largest score of a starting position
LEVEL_NODES = 50000


def level_starts(engine, count, seed):
    from play.board import to_vector
    from play.match import starting_positions
    found = []
    for s in starting_positions(10 * count, seed)[::2]:  # openings and middle games
        engine.reset()
        if abs(engine.search(to_vector(s.board, s.current_player), max_nodes=LEVEL_NODES)[1]) <= LEVEL:
            found.append(s)
    np.random.default_rng(seed).shuffle(found)
    return found[:count]


def work(job):
    seed, name, nodes, player, seconds, target, games = job
    import random
    from engine.alphabeta import AlphaBeta
    from models.loader import load_model
    from play.styles import choose, get_style, policy_of, win_chance
    import torch
    torch.set_num_threads(1)
    us, them, rng = AlphaBeta(), AlphaBeta(), random.Random(seed)
    usual = policy_of(load_model(os.path.join('models', 'makhos_iter_162.pt'), device='cpu')) if name in ('risky', 'explorer') else None
    style = get_style(name, target=target) if name == 'rival' else name
    starts, results, end = [s for s in level_starts(us, (games + 1) // 2, seed) for _ in range(2)], [], time.time() + seconds
    for k, start in enumerate(starts):
        if time.time() > end:
            break
        state, side, chances, tricks = start.clone(), 1 if k % 2 else -1, [], 0
        past = [state]
        while not state.is_game_over()[0]:
            if state.current_player == side:
                d = choose(state, style, us, nodes, usual, rng, past)
                tricks += bool(d.sacrifice and d.sacrifice.real)
                if d.score is not None:
                    chances.append(win_chance(d.score))
            else:
                d = choose(state, 'master', them, player, None, rng)
            state = d.state
            past.append(state)
        winner = state.is_game_over()[1] * side
        c = np.array(chances)
        results.append((winner == -1, winner == 0, np.mean((c > 0.2) & (c < 0.8)), tricks))
    return results


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--styles', nargs='+', default=['trickster', 'risky', 'rival'])
    ap.add_argument('--nodes', type=int, default=50000)
    ap.add_argument('--player-nodes', nargs='+', type=int, default=[300, 3000])
    ap.add_argument('--target', type=int, default=0)
    ap.add_argument('--seconds', type=float, default=3600, help='stop early after this long')
    ap.add_argument('--games', type=int, default=40, help='for each style and player')
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()
    jobs = [(i, s, args.nodes, p, args.seconds, args.target, args.games // 2)
            for p in args.player_nodes for s in args.styles for i in range(2)]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        done = list(pool.map(work, jobs))
    for j in range(0, len(jobs), 2):
        r = np.array(done[j] + done[j + 1], float)
        se = 1.96 * (r[:, 0] + r[:, 1] / 2).std() / len(r) ** 0.5
        print(f"player {jobs[j][3]:>5} nodes vs {jobs[j][1]:<9}: {len(r)} games | player wins {r[:, 0].mean():.0%}, draws {r[:, 1].mean():.0%} "
              f"(score {(r[:, 0] + r[:, 1] / 2).mean():.0%} +/- {se:.0%}) | game still open in {r[:, 2].mean():.0%} of moves | {r[:, 3].mean():.1f} sacrifices")
