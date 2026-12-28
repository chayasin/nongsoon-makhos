"""
Where real, sound tricks come up (makhos/measure/supply.py): in which positions, and after which openings. From self-play games, both sides.

    python -m makhos.measure.supply_where --seconds 600 --part 0 --out out/w0.json     look at games of half of the files
    python -m makhos.measure.supply_where --find out/w0.json --confirm out/w1.json     fit on one half, test on the other
    python -m makhos.measure.supply_where --first --seconds 600 --out out/first.json   what each of his first moves brings him

Shallower than supply.py (forced.NODES), so that thousands of games fit into half an hour.
"""
import argparse
import concurrent.futures
import glob
import json
import os
import random
import time

import numpy as np

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import DECIDED
from makhos.measure.supply import candidates
from makhos.paths import GAMES
from makhos.play import forced
from makhos.play.board import moves
from makhos.play.sen import is_sen

COST = 8  # below the best move at most
EVEN = 25  # score of an opening that counts as level
FEATURES = ('men of both on their first two rows', 'men past the middle', 'men on the edge', 'men in the centre', 'men that touch an enemy',
            'men with a friend behind', 'difference in rows advanced', 'moves of both')


def features(board):
    """What a board looks like, the same for both sides."""
    rows, cols = np.arange(32) // 4, np.arange(32) % 4 * 2 + (np.arange(32) // 4 % 2 == 0)
    grid = np.zeros((10, 10), int)
    grid[rows + 1, cols + 1] = board
    ours, theirs = board > 0, board < 0
    man = np.abs(board) == 1
    ahead = np.where(ours, 7 - rows, rows)
    near = [[grid[r + 1 + a, c + 1 + b] for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))] for r, c in zip(rows, cols)]
    touch = [any(x * int(board[i]) < 0 for x in near[i]) for i in range(32)]
    behind = [any(x * int(board[i]) > 0 for x in (near[i][:2] if ours[i] else near[i][2:])) for i in range(32)]
    return [int(x) for x in ((man & (ahead < 2)).sum(), (man & (ahead >= 4)).sum(), (man & ((cols == 0) | (cols == 7))).sum(),
                             (man & (cols >= 2) & (cols <= 5) & (rows >= 2) & (rows <= 5)).sum(), (man & touch).sum(), (man & behind).sum(),
                             abs(int(ahead[ours & man].sum()) - int(ahead[theirs & man].sum())), len(moves(board)[0]) + len(moves(-board[::-1])[0]))]


def tricks(engine, before, board):
    """Kinds of the real, sound tricks within COST of the best move."""
    found = candidates(engine, board)
    if not found:
        return []
    engine.reset()
    now = np.asarray(engine.analyse(board, max_nodes=forced.NODES)[1])
    best = int(now.max())
    found = {i: k for i, k in found.items() if now[i] >= best - COST and forced.chance(now[i]) >= forced.LOST}
    if not found or abs(best) > DECIDED:
        return []
    engine.reset()
    had = float(forced.chance(-engine.search(before, max_nodes=forced.NODES)[1]))
    if had > forced.OPEN:
        return []
    outs = moves(board)[0]
    return ['sen' if k == 'slow' and is_sen(engine, board, outs[i]) else k
            for i, k in found.items() if abs(float(forced.chance(now[i])) - had) <= forced.MISTAKE]


def look(job):
    from makhos.engine.rust import fast_engine
    path, seconds, seed = job
    d, rng, engine, out = np.load(path), np.random.default_rng(seed), fast_engine(), []
    boards, games, scores = d['boards'], d['games'], d['scores']
    first = np.flatnonzero(np.r_[True, games[1:] != games[:-1]])
    last = np.r_[first[1:], len(games)]
    level = [k for k in range(len(first)) if np.count_nonzero(boards[first[k]]) == 16 and abs(int(scores[first[k]])) <= EVEN and last[k] - first[k] > 10]
    end = time.time() + seconds
    for k in rng.permutation(level):
        if time.time() > end:
            break
        rows = []
        for i in range(first[k] + 1, last[k]):
            pieces = np.count_nonzero(boards[i])
            if pieces > tb.MAX_PIECES and forced.reply_of(boards[i - 1], boards[i]):
                rows.append([int(pieces), int((np.abs(boards[i]) == 2).sum()), abs(int(scores[i])), features(boards[i]), tricks(engine, boards[i - 1], boards[i])])
        out.append(dict(start=boards[first[k]].tolist(), score=int(scores[first[k]]), length=int(last[k] - first[k]), rows=rows))
    return out


def first_moves(job):
    """Games between two engines of 5000 nodes from the beginning, after each first move in turn: tricks there for the side that made it."""
    from makhos.engine.rules import MakhosState
    from makhos.engine.rust import fast_engine
    from makhos.play.board import play, to_vector
    from makhos.play.styles import choose
    seconds, seed = job
    engine, judge, start, out = fast_engine(), fast_engine(), MakhosState(), []
    side = start.current_player
    openings, end = moves(to_vector(start.board, side))[0], time.time() + seconds
    for n in range(10 ** 6):
        if time.time() > end:
            break
        k, rng = n % len(openings), random.Random(1000003 * seed + n)
        state, before, count = play(start, openings[k])[1], None, 0
        for _ in range(160):
            board = to_vector(state.board, state.current_player)
            exact = tb.probe(engine.table, board)
            if exact is not None or state.is_game_over()[0]:
                winner = state.is_game_over()[1] if exact is None else exact * state.current_player
                break
            d = choose(state, 'master', engine, 5000, rng=rng)
            if before is not None and state.current_player == side and d.reason != 'only move' and d.score:
                count += bool(tricks(judge, before, board))
            before, state = board, d.state
        else:
            winner = 0
        out.append((k, count, (winner * side + 1) / 2))
    return out


def first_report(games, engine):
    from makhos.engine.rules import MakhosState
    from makhos.play.board import to_vector
    start = MakhosState()
    outs, _ = moves(to_vector(start.board, start.current_player))
    worth = [-engine.search(-o[::-1], max_nodes=2000000)[1] for o in outs]
    seen, halves = {}, ([], [])
    for g in games:
        seen[g[0]] = seen.get(g[0], 0) + 1
        halves[seen[g[0]] % 2].append(g)
    of = lambda half, k: np.array([g[1] for g in half if g[0] == k], float)
    for k, w in enumerate(worth):
        print(f'   first move {k}: score {w:4}, result {np.mean([g[2] for g in games if g[0] == k]):.1%}, tricks a game {mean(of(halves[0], k))} | {mean(of(halves[1], k))}')
    near = [k for k, w in enumerate(worth) if w >= max(worth) - COST]
    best = max(near, key=lambda k: of(halves[0], k).mean())
    rest = np.concatenate([of(halves[1], k) for k in near if k != best])
    top = of(halves[1], best)
    margin = 1.96 * (top.var(ddof=1) / len(top) + rest.var(ddof=1) / len(rest)) ** 0.5
    print(f'   near-equal first moves {near}; most tricks in one half: {best}; in the other half it brings {top.mean() - rest.mean():+.3f} +/- {margin:.3f} a game against the others')


def mean(v):
    v = np.asarray(v, float)
    return f'{v.mean():.3f} +/- {1.96 * v.std(ddof=1) / len(v) ** 0.5:.3f}'


def rate(games, choose):
    """Tricks per 100 positions that `choose` accepts, with a margin that treats the games as the independent units."""
    n = np.array([sum(choose(r) for r in g['rows']) for g in games], float)
    hits = np.array([sum(choose(r) and bool(r[4]) for r in g['rows']) for g in games], float)
    p = hits.sum() / max(1, n.sum())
    return f'{100 * p:5.2f} +/- {196 * np.sqrt(((hits - p * n) ** 2).sum()) / max(1, n.sum()):.2f}  ({int(n.sum())} positions)'


def per_game(g):
    """Positions with a trick, without the dead level ones (score 0), where nothing matters any more and almost anything is `real`."""
    return sum(bool(r[4]) and r[2] > 0 for r in g['rows'])


def report(find, confirm):
    for name, games in (('finding', find), ('confirming', confirm)):
        print(f'{name}: {len(games)} games, {sum(len(g["rows"]) for g in games)} positions, tricks per game {mean([per_game(g) for g in games])}, with the dead level ones {mean([sum(bool(r[4]) for r in g["rows"]) for g in games])}')
        alive = [dict(g, rows=[r for r in g['rows'] if r[2] > 0]) for g in games]
        for what, bands, value in (('pieces', ((6, 8), (9, 11), (12, 14), (15, 16)), lambda r: r[0]), ('kings', ((0, 0), (1, 1), (2, 9)), lambda r: r[1]),
                                   ('score', ((0, 0), (1, 30), (31, 80), (81, 9999)), lambda r: r[2])):
            for lo, hi in bands:
                print(f'   {what} {lo}-{hi}: {rate(games if what == 'score' else alive, lambda r: lo <= value(r) <= hi)}')
    print('structure of positions with 9 or more men and no king: per 100 positions, lowest and highest third (thirds from the finding half)')
    plain = lambda r: r[1] == 0 and r[0] >= 9 and r[2] > 0
    for j, name in enumerate(FEATURES):
        lo, hi = np.percentile([r[3][j] for g in find for r in g['rows'] if plain(r)], (33.3, 66.7))
        print(f'   {name:38}' + ' | '.join(f'<= {lo:.0f}: {rate(g, lambda r: plain(r) and r[3][j] <= lo)}, > {hi:.0f}: {rate(g, lambda r: plain(r) and r[3][j] > hi)}'
                                          for g in (find, confirm)))
    design = lambda games: np.array([features(np.array(g['start'], np.int8)) for g in games], float)
    a, b, y, z = design(find), design(confirm), np.array([per_game(g) for g in find], float), np.array([per_game(g) for g in confirm], float)
    m, s = a.mean(0), a.std(0) + 1e-9
    x = (a - m) / s
    w = np.linalg.solve(x.T @ x + 50 * np.eye(x.shape[1]), x.T @ (y - y.mean()))
    guess = (b - m) / s @ w
    print('openings, fitted on the finding half:', {f: round(float(v), 3) for f, v in zip(FEATURES, w)})
    r = np.corrcoef(guess, z)[0, 1]
    print(f'   on the confirming half: correlation {r:.3f} +/- {1.96 / len(z) ** 0.5:.3f}')
    for share in (0.5, 0.25, 0.1):
        top = guess >= np.quantile(guess, 1 - share)
        margin = 1.96 * (z[top].var(ddof=1) / top.sum() + z.var(ddof=1) / len(z)) ** 0.5
        print(f'   best {share:.0%} of the openings by the fit: {mean(z[top])} tricks a game, {z[top].mean() - z.mean():+.3f} +/- {margin:.3f} against all')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--part', type=int, default=0, choices=(0, 1))
    ap.add_argument('--out')
    ap.add_argument('--first', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--find', nargs='+')
    ap.add_argument('--confirm', nargs='+')
    a = ap.parse_args()
    if a.find:
        read = lambda files: [g for f in files for g in json.load(open(f, encoding='utf-8'))]
        find = read(a.find)
        known = {tuple(g['start']) for g in find}
        report(find, [g for g in read(a.confirm) if tuple(g['start']) not in known])
        raise SystemExit
    if a.first:
        from makhos.engine.rust import fast_engine
        with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
            games = [g for part in pool.map(first_moves, [(a.seconds, a.seed + i) for i in range(a.workers)]) for g in part]
        json.dump(games, open(a.out, 'w', encoding='utf-8'))
        print(len(games), 'games')
        first_report(games, fast_engine())
        raise SystemExit
    files = sorted(glob.glob(os.path.join(GAMES, '*.npz')), key=os.path.getsize)[-40:][a.part::2]
    with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
        games = [g for part in pool.map(look, [(files[-1 - i], a.seconds, i) for i in range(a.workers)]) for g in part]
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(games, open(a.out, 'w', encoding='utf-8'))
    print(len(games), 'games', mean([per_game(g) for g in games]))
