"""
Fast self-play: many games at once on top of makhos/neural/fast_search.py.

    python -m makhos.neural.fast_selfplay models/makhos_iter_169.pt --games 512     measure the speed

Games stopped at the move limit have no known result. They are dropped by default, so they never
reach the value target as false draws. With unfinished='nan' their positions are kept for the
policy target and have value NaN, which the training loss must mask.
"""
import numpy as np

from makhos.engine import tablebase as tb
from makhos.neural.env import MakhosEnv
from makhos.neural.fast_search import DRAW_PLIES, NO_TABLE, _forced, _judge, _key, _step, fresh_history, search

def positions_from_envs(envs):
    """Boards, players, clocks and history of MakhosEnv objects, ready for search()."""
    boards = np.stack([e._get_perspective_board() for e in envs])
    players = np.array([e.state.current_player for e in envs], np.int64)
    clocks, hist = fresh_history(boards)
    for g, env in enumerate(envs):
        clock = clocks[g] = env.state.moves_without_capture
        if clock > DRAW_PLIES:
            raise ValueError("game is already drawn")
        hist[g] = 0
        # The engine keeps counts, not order; only the side to move of each past position matters
        slots = {players[g]: list(range(clock - 2, -1, -2)), -players[g]: list(range(clock - 1, -1, -2))}
        now = _key(boards[g])
        hist[g, clock] = now
        for (rows, player), count in env.state.state_history.items():
            vec = np.array([rows[i // 4][(i % 4) * 2 + (1 if (i // 4) % 2 == 0 else 0)] for i in range(32)], np.int8)
            key = _key(vec if player == 1 else np.ascontiguousarray(-vec[::-1]))
            for _ in range(count - (player == players[g] and key == now)):
                if slots[player]:
                    hist[g, slots[player].pop()] = key
    return boards, players, clocks, hist


def temperatures(turns, pieces):
    """Same schedule as makhos/neural/selfplay.py."""
    return np.where((turns < 20) | (pieces >= 12), 1.0, np.where((turns < 40) | (pieces >= 8), 0.5, 0.1))


def visit_policy(visits, temperature):
    """Visit counts (B, 1024) to move probabilities; temperature is one number per row, above 0."""
    p = visits / visits.max(axis=1, keepdims=True)
    p **= 1.0 / np.asarray(temperature)[:, None]
    return p / p.sum(axis=1, keepdims=True)


def play_games(evaluate, starts, sims, batch=512, max_turns=200, table=None, stop_at_table=True, c_puct=1.5,
               noise=0.25, alpha=0.3, temperature=temperatures, unfinished='drop', rng=None,
               stats=None):
    """
    Self-play from every start; finished games are replaced until all starts are used.

    Args:
        evaluate, sims, c_puct, noise, alpha, table: as in fast_search.search.
        starts: number of games from the normal opening position, a list of MakhosEnv,
            or boards (S, 32) with the side to move playing up.
        batch: games running at the same time.
        max_turns: plies after which a game is stopped as unfinished.
        stop_at_table: end a game with the exact result once the tablebase covers it.
        temperature: function (turns, pieces) -> temperature per game, all above 0.
        unfinished: 'drop' removes games stopped at max_turns, 'nan' keeps them with value NaN.
        stats: optional dict, filled with per-game 'winner' (1, -1, 0, or NaN if unfinished) and
            'length', and per-position 'game' (index into starts).
    Returns:
        states (N, 32) int8, policies (N, 1024) float32, values (N,) float32: result for the side to
        move. list(zip(states, policies, values)) is what makhos/neural/train.py keeps in its replay buffer.
    """
    if unfinished not in ('drop', 'nan'):
        raise ValueError("unfinished must be 'drop' or 'nan'")
    rng = np.random.default_rng() if rng is None else rng
    if isinstance(starts, (int, np.integer)):
        starts = np.repeat(MakhosEnv()._get_perspective_board()[None], starts, axis=0)
    if isinstance(starts, np.ndarray):
        start_boards = starts.astype(np.int8)
        start_players = np.ones(len(starts), np.int64)
        start_clocks, start_hist = fresh_history(start_boards)
    else:
        start_boards, start_players, start_clocks, start_hist = positions_from_envs(starts)
    total = len(start_boards)
    judge_table = np.asarray(table) if table is not None and stop_at_table else NO_TABLE
    winner, length = np.full(total, np.nan), np.zeros(total, np.int64)
    seen = []  # one (states, policies, players, game ids) entry per step

    # active games
    game = np.zeros(0, np.int64)
    boards, players = start_boards[:0], start_players[:0]
    clocks, hist = start_clocks[:0], start_hist[:0]
    used = 0
    while True:
        new = np.arange(used, min(total, used + batch - len(game)))
        if len(new):
            used += len(new)
            game = np.concatenate([game, new])
            boards = np.concatenate([boards, start_boards[new]])
            players = np.concatenate([players, start_players[new]])
            clocks = np.concatenate([clocks, start_clocks[new]])
            hist = np.concatenate([hist, start_hist[new]])
        if not len(game):
            break
        over, result = np.zeros(len(game), np.bool_), np.zeros(len(game), np.int64)
        _judge(boards, clocks, hist, judge_table, over, result)
        winner[game[over]] = (result * players)[over]
        keep = ~over & (length[game] < max_turns)
        if not keep.all():
            game, boards, players, clocks, hist = (x[keep] for x in (game, boards, players, clocks, hist))
            continue

        actions = np.zeros(len(game), np.int64)
        _forced(boards, actions)
        policy = np.zeros((len(game), 1024), np.float32)
        free = np.flatnonzero(actions < 0)
        if len(free) < len(game):  # nothing to search: play the forced moves first
            move = np.flatnonzero(actions >= 0)
            policy[move, actions[move]] = 1.0
        else:
            move = free
            visits, _ = search(evaluate, boards, sims, c_puct, noise, alpha, table,
                               players, clocks, hist, rng)
            policy = visit_policy(visits, temperature(length[game], np.count_nonzero(boards, axis=1)))
            cumulative = policy.cumsum(axis=1)
            actions = (cumulative > rng.random((len(game), 1)) * cumulative[:, -1:]).argmax(axis=1)
        seen.append((boards[move], policy[move].astype(np.float32), players[move], game[move]))
        b, p, c, h = boards[move], players[move], clocks[move], hist[move]
        if not _step(b, p, c, h, actions[move]):
            raise RuntimeError("search returned an illegal move")
        boards[move], players[move], clocks[move], hist[move] = b, p, c, h
        length[game[move]] += 1

    if seen:
        states, policies, movers, ids = (np.concatenate(x) for x in zip(*seen))
    else:
        states, policies = np.zeros((0, 32), np.int8), np.zeros((0, 1024), np.float32)
        movers = ids = np.zeros(0, np.int64)
    values = (winner[ids] * movers).astype(np.float32) + 0.0
    if unfinished == 'drop':
        known = ~np.isnan(values)
        states, policies, values, ids = states[known], policies[known], values[known], ids[known]
    if stats is not None:
        stats.update(winner=winner, length=length, game=ids)
    return states, policies, values


if __name__ == "__main__":
    import argparse
    import time

    import torch

    from makhos.neural.net import MakhosNet
    from makhos.neural.fast_search import network_evaluator

    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--games', type=int, default=512)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--sims', type=int, default=40)
    ap.add_argument('--max-turns', type=int, default=200)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    net = MakhosNet()
    net.load_state_dict(torch.load(args.model, map_location='cpu'))
    evaluate = network_evaluator(net, args.device)
    table = tb.load()
    play_games(evaluate, 4, 4, max_turns=4, table=table)  # compile and warm up
    info, t = {}, time.perf_counter()
    states, _, values = play_games(evaluate, args.games, args.sims, args.batch, args.max_turns, table, stats=info)
    t = time.perf_counter() - t
    w = info['winner']
    print(f"{args.games} games, {info['length'].sum()} plies in {t:.1f}s: {args.games / t * 60:.0f} games/min, "
          f"{info['length'].sum() / t:.0f} plies/s | mean length {info['length'].mean():.1f} | "
          f"first player +{(w == 1).sum()} ={(w == 0).sum()} -{(w == -1).sum()} "
          f"unfinished {np.isnan(w).sum()} | kept {len(states)} positions")
