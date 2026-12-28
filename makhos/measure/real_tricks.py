"""
Real tricks and gifts per game (makhos/play/forced.py), how deep they are, and the score of Trickster against a plain opponent:
Master with fewer nodes. Every setting plays the same openings with both colours and the same chances.

    python -m makhos.measure.real_tricks --seconds 600 --workers 2 "" "chance=False"
    python -m makhos.measure.real_tricks --sum out/a.json out/b.json      add up finished runs
"""
import argparse
import concurrent.futures
import json
import os
import random
import time

import numpy as np

from makhos.engine import tablebase as tb
from makhos.play import cool, forced
from makhos.play.board import moves, to_vector
from makhos.play.styles import choose, get_style

TRICKS = {'umbrella': 'rom', 'shot': 'shot', 'combination': 'shot', 'sacrifice': 'shot', 'sen': 'sen'}
_engines = []


def _init():
    from makhos.engine.rust import fast_engine
    _engines[:] = fast_engine(), fast_engine()  # what one side has searched must not help the other


def play(start, side, limits, nodes, theirs, seed):
    """One game: score, half-moves, seconds and number of our moves, and the tricks we played, judged after the game."""
    (us, them), state, rng, past = _engines, start.clone(), random.Random(seed), [start]
    style, found, spent, turns, steered, winner = get_style('trickster', **limits), [], 0.0, 0, 0, 0
    for _ in range(200):
        exact = tb.probe(us.table, to_vector(state.board, state.current_player))
        if exact is not None:
            winner = exact * state.current_player
            break
        over, winner = state.is_game_over()[:2]
        if over:
            break
        if state.current_player == side:
            began = time.perf_counter()
            d = choose(state, style, us, nodes, rng=rng, past=past)
            spent, turns, steered = spent + time.perf_counter() - began, turns + 1, steered + (d.reason == 'steering')
            if d.reason in TRICKS and len(past) > 1:
                found.append((past[-2], state, d))
        else:
            d = choose(state, 'master', them, theirs, rng=rng)
        state = d.state
        past.append(state)
    else:
        winner = 0
    tricks = []
    for before, now, d in found:
        board = to_vector(now.board, side)
        k = next(i for i, o in enumerate(moves(board)[0]) if np.array_equal(o, to_vector(d.state.board, side)))
        us.reset()
        score = us.analyse(board, max_nodes=forced.NODES)[1][k]
        x = forced.judge(us, to_vector(before.board, -side), board, k, int(score), TRICKS[d.reason])
        if x:
            tricks.append(dict(x, beauty=float(cool.tricks(us, board)[k]), drop=d.drop, reason=d.reason))
    return dict(score=(winner * side + 1) / 2, plies=len(past) - 1, seconds=spent, turns=turns, steered=steered, tricks=tricks)


def pair(job):
    k, start, settings, nodes, theirs, end = job
    if time.time() > end:
        return None
    return dict(start=k, games=[[play(start, side, x, nodes, theirs, k) for side in (1, -1)] for x in settings])


DEEP = 6  # half-moves: seen by no shallower search, or the material does not come back sooner


def _good(x):
    return x['real'] and x['sound']


VALUES = {
    'score': lambda g: g['score'],
    'real': lambda g: sum(x['real'] for x in g['tricks']),
    'gifts': lambda g: sum(not x['real'] for x in g['tricks']),
    'real and sound': lambda g: sum(_good(x) for x in g['tricks']),
    'real, sound and deep': lambda g: sum(_good(x) and ((x['seen'] or 0) >= DEEP or (x['back'] or 99) >= DEEP) for x in g['tricks']),
    'unsound': lambda g: sum(x['mistake'] < -forced.MISTAKE for x in g['tricks']),
    '  of these rom': lambda g: sum(_good(x) and x['kind'] == 'rom' for x in g['tricks']),
    '  of these shot': lambda g: sum(_good(x) and x['kind'] == 'shot' for x in g['tricks']),
    '  of these sen': lambda g: sum(_good(x) and x['kind'] == 'sen' for x in g['tricks']),
    'steered': lambda g: g['steered'],
    'ms a move': lambda g: 1000 * g['seconds'] / max(1, g['turns']),
}


def report(settings, pairs):
    print(len(pairs), 'openings, both colours; margins are 95%, and the openings are the independent units')
    for i, name in enumerate(settings):
        print(f"\n{name or 'as it was'}")
        for what, value in VALUES.items():
            v = np.array([[np.mean([value(g) for g in p['games'][j]]) for j in (0, i)] for p in pairs])
            margin = lambda x: 1.96 * x.std(ddof=1) / len(x) ** 0.5
            line = f'    {what:28} {v[:, 1].mean():7.3f} +/- {margin(v[:, 1]):.3f}'
            print(line + (f'   change {(v[:, 1] - v[:, 0]).mean():+.3f} +/- {margin(v[:, 1] - v[:, 0]):.3f}' if i else ''))
        for group in ('real', 'gift'):
            tricks = [x for p in pairs for g in p['games'][i] for x in g['tricks'] if (_good(x) if group == 'real' else not x['real'])]
            if tricks:
                seen, back = ([x[k] or 99 for x in tricks] for k in ('seen', 'back'))
                print(f'    {group}{" and sound" if group == "real" else ""}: {len(tricks)} tricks, seen from depth {np.median(seen):.0f} (median), never by 16: {np.mean(np.array(seen) == 99):.0%};'
                      f' back after {np.median(back):.0f}, never by 30: {np.mean(np.array(back) == 99):.0%}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('settings', nargs='*', default=[''], help='limits of makhos/play/styles.py, such as "chance=False"')
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--nodes', type=int, default=50000)
    ap.add_argument('--theirs', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', help='keep every game and trick here')
    ap.add_argument('--sum', nargs='+', help='only add up these files')
    a = ap.parse_args()
    if a.sum:
        runs = [json.load(open(f, encoding='utf-8')) for f in a.sum]
        report(runs[0]['settings'], [p for r in runs for p in r['pairs']])
        raise SystemExit
    from makhos.measure.styles import starting_positions
    starts, end = starting_positions(1000, a.seed), time.time() + a.seconds
    limits = [eval(f'dict({x})') for x in a.settings]
    order = np.random.default_rng(a.seed).permutation(len(starts))
    with concurrent.futures.ProcessPoolExecutor(a.workers, initializer=_init) as pool:
        pairs = [p for p in pool.map(pair, [(int(k), starts[k], limits, a.nodes, a.theirs, end) for k in order]) if p]
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(dict(settings=a.settings, nodes=a.nodes, theirs=a.theirs, pairs=pairs), f)
    report(a.settings, pairs)
