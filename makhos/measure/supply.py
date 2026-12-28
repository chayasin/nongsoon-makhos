"""
Why does Trickster show few real sacrifices: are they not there, or does he not play them?

    python -m makhos.measure.supply --seconds 600 --seed 1 --out out/supply.json      play against Master and list every one that was there
    python -m makhos.measure.supply --sum out/supply.json                             add up finished runs

A deep search looks at each of his turns. A move counts if it gives something away on purpose (KINDS), the opponent's move before
was no mistake, and it keeps what we had: `real` and `sound` as in makhos/play/forced.py. For each one that he did not play, the
steps of makhos/play/styles.py are gone through again with the search he had, to see where it was lost.
"""
import argparse
import concurrent.futures
import json
import os
import random
import time
from collections import Counter

import numpy as np

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import DECIDED
from makhos.play import cool, forced, styles
from makhos.play.board import moves, play, previous_hashes, to_vector
from makhos.play.chains import find_chains
from makhos.play.sacrifice import analyse, can_capture, forced_line
from makhos.play.sen import is_sen
from makhos.play.umbrella import find as find_shots
from makhos.play.umbrella import find_grand, find_rom

DEEP = 1000000  # nodes
QUICK = 50000  # nodes of the look that sorts out the hopeless ones
HOPELESS = 60  # score below the best move in that look
KINDS = ('rom', 'shot', 'sen', 'slow')  # slow: down after the forced captures, but the material is back within 8 half-moves of play
MARGINS = (0, 8, 15, 30)
MAX_PLIES = 200
TRICKS = ('umbrella', 'shot', 'combination', 'sacrifice', 'sen')


def candidates(engine, board):
    """{index in moves(board): kind} of all moves that give something away on purpose, with no regard to whether they are good."""
    outs, _ = moves(board)
    if len(outs) < 2 or (outs[0] < 0).sum() < (board < 0).sum():
        return {}
    offers = [i for i, o in enumerate(outs) if can_capture(-o[::-1])]
    if not offers:
        return {}
    roms, sacs, beauty = find_rom(board), analyse(board), cool.tricks(engine, board)
    shots = {**find_shots(board), **find_grand(board), **(find_chains(engine.table, board) if engine.table is not None else {})}
    lines = [forced_line(board, o) for o in outs]
    free = any(x is None or x.net >= 0 for x in lines)  # not everything loses something
    found = {}
    for i in offers:
        if i in roms:
            found[i] = 'rom'
        elif i in shots or beauty[i] > 0 or i in sacs and sacs[i].kind == 'combination':
            found[i] = 'shot'
        elif free and lines[i] is not None and lines[i].net < 0:
            found[i] = 'slow'  # or a เซ่น, which takes searches to tell
    return found


def audit(engine, before, state):
    """Every trick on the board worth a deep look, with deep scores: those of the best move, before the opponent moved, and of the trick."""
    board = to_vector(state.board, state.current_player)
    found = candidates(engine, board)
    if not found:
        return []
    outs, acts = moves(board)
    engine.reset()
    now = np.asarray(engine.analyse(board, max_nodes=QUICK, previous=previous_hashes(state))[1])
    found = {i: k for i, k in found.items() if now[i] >= now.max() - HOPELESS}
    if not found:
        return []
    act, best, depth, _ = engine.search(board, max_nodes=DEEP, previous=previous_hashes(state))
    if abs(best) > DECIDED:
        return []
    had = -engine.search(to_vector(before.board, before.current_player), max_nodes=DEEP, previous=previous_hashes(before))[1]
    if forced.chance(had) > forced.OPEN:
        return []
    scores = {}
    for i in found:
        new = play(state, outs[i])[1]
        scores[i] = 0 if new.is_game_over() == (True, 0) else -engine.search(
            to_vector(new.board, new.current_player), max_nodes=DEEP, max_depth=max(1, depth - 1), previous=previous_hashes(new))[1]
    best = max([best, *scores.values()])
    out = []
    for i, kind in found.items():
        cost, change = best - scores[i], float(forced.chance(scores[i]) - forced.chance(had))
        if cost > max(MARGINS):
            continue
        blunder = float(forced.chance(best) - forced.chance(had)) > forced.MISTAKE
        if kind == 'slow' and is_sen(engine, board, outs[i]):
            kind = 'sen'
        out.append(dict(act=int(acts[i]), index=i, kind=kind, cost=int(cost), score=int(scores[i]), had=int(had), best=int(best), blunder=blunder,
                        real=change <= forced.MISTAKE, sound=change >= -forced.MISTAKE and float(forced.chance(scores[i])) >= forced.LOST))
    for x in out:
        if x['real'] and x['sound']:
            engine.reset()
            x.update(seen=forced.seen_from(engine, board, x['act']), back=forced.comes_back(engine, board, outs[x['index']]))
    return out


def why(engine, state, index, nodes, style):
    """The step of styles.choose() at which Trickster lost sight of moves(board)[index]."""
    board = to_vector(state.board, state.current_player)
    outs, acts = moves(board)
    previous = previous_hashes(state)
    engine.reset()
    best, best_score, depth = styles._strongest(engine, board, acts, nodes, previous)
    sacs, roms, shots = analyse(board), find_rom(board), {**find_shots(board), **find_grand(board)}
    for i, chain in find_chains(engine.table, board).items():
        if i not in shots or shots[i].size < chain.size:
            shots[i] = chain
    liked = styles._liked(style, best_score, board, acts, sacs, roms, shots, None)
    if index not in liked:
        return 'no finder sees it'
    if best_score < -DECIDED:
        return 'other'
    scores, _ = styles._score_all(engine, board, nodes, previous)
    top = int(scores.max())
    liked = [i for i in liked if i == best or styles._proven(shots.get(i)) or styles._allowed(int(scores[i]), top, style)]
    if index not in liked:
        return 'cost limit, quick look'
    liked.sort(key=lambda i: (styles._size(sacs.get(i), roms.get(i), shots.get(i)), scores[i]), reverse=True)
    for n, i in enumerate(liked):
        if n == styles.MAX_CHECKS:
            return 'outranked'
        score = best_score if i == best else styles._check(engine, play(state, outs[i])[1], nodes, depth)
        if styles._proven(shots.get(i)):
            score = styles.WIN
        verdict = None
        if score is None or not styles._allowed(score, best_score, style):
            verdict = 'refuted by _check'
        elif i not in roms and i not in shots and sacs[i].kind == 'sacrifice' and not sacs[i].beautiful:
            verdict = ('cost limit for เซ่น' if best_score - score > style.sen else
                       None if is_sen(engine, board, outs[i]) else 'is_sen says no')
        if i == index:
            return verdict or 'other'
        if verdict is None:
            return 'outranked'
    return 'other'


def game(engines, start, side, seed, nodes, theirs, limits):
    (us, them), state, rng = engines, start.clone(), random.Random(seed)
    style, turns, before = styles.get_style('trickster', **limits), [], None
    winner = 0
    for ply in range(MAX_PLIES):
        exact = tb.probe(us.table, to_vector(state.board, state.current_player))
        if exact is not None:
            winner = exact * state.current_player
            break
        over, winner = state.is_game_over()[:2]
        if over:
            break
        ours = state.current_player == side
        d = styles.choose(state, style if ours else 'master', us if ours else them, nodes if ours else theirs, rng=rng)
        if ours and before is not None and d.reason != 'only move':
            turns.append((ply, before, state, d))
        before, state = state, d.state
    else:
        winner = 0
    rows = []
    for ply, before, now, d in turns:
        board, after = to_vector(now.board, side), to_vector(d.state.board, side)
        tricks = audit(us, before, now)
        for x in tricks:
            x['played'] = bool(np.array_equal(moves(board)[0][x['index']], after))
            if x['real'] and x['sound'] and not x['played']:
                x['why'] = why(us, now, x['index'], nodes, style)
        rows.append(dict(ply=ply, board=board.tolist(), before=to_vector(before.board, -side).tolist(), reason=d.reason, score=d.score, tricks=tricks))
    return dict(score=(winner * side + 1) / 2, turns=rows)


_engines = []


def _init():
    from makhos.engine.rust import fast_engine
    _engines[:] = fast_engine(), fast_engine()


def pair(job):
    k, start, a, end = job
    if time.time() > end:
        return None
    return dict(start=k, games=[game(_engines, start, side, k, a.nodes, a.theirs, {}) for side in (1, -1)])


def per_game(pairs, count):
    """'mean +/- 95% margin' of count(turn's tricks) per game; the openings are the independent units."""
    v = np.array([np.mean([sum(count(t) for t in g['turns']) for g in p['games']]) for p in pairs], float)
    return f'{v.mean():.3f} +/- {1.96 * v.std(ddof=1) / len(v) ** 0.5:.3f}'


def good(x, margin=max(MARGINS), kinds=KINDS):
    return x['real'] and x['sound'] and x['cost'] <= margin and x['kind'] in kinds


def deep(x):
    return (x['seen'] or 0) >= 6 or (x['back'] or 99) >= 6


def report(pairs, title='all positions'):
    print(f'\n{title}:')
    games = [g for p in pairs for g in p['games']]
    print(len(pairs), 'openings with both colours;', len(games), 'games;', sum(len(g['turns']) for g in games), 'turns; score', np.mean([g['score'] for g in games]).round(3))
    print('turns per game with a real, sound trick within a margin of the best move')
    for m in MARGINS:
        print(f'  {m:2}: any {per_game(pairs, lambda t: any(good(x, m) for x in t["tricks"]))}, deep {per_game(pairs, lambda t: any(good(x, m) and deep(x) for x in t["tricks"]))}'
              f'; ' + ', '.join(f'{k} {per_game(pairs, lambda t: any(good(x, m, (k,)) for x in t["tricks"]))}' for k in KINDS))
    print('  no blunder before, whatever the trick costs up to 30:', per_game(pairs, lambda t: any(not x['blunder'] for x in t['tricks'])))
    print('  played as a trick, not just as the best move:', per_game(pairs, lambda t: t['reason'] in TRICKS and any(good(x) and x['played'] for x in t['tricks'])))
    print('  played:', per_game(pairs, lambda t: any(good(x) and x['played'] for x in t['tricks'])))
    print('  games with at least one there:', round(np.mean([any(good(x) for t in g['turns'] for x in t['tricks']) for g in games]), 3))
    for name, some in (('all', lambda x: True), ('deep', deep), *((k, lambda x, k=k: x['kind'] == k) for k in KINDS)):
        lost = Counter('played' if x['played'] else x['why'] for g in games for t in g['turns'] for x in t['tricks'] if good(x) and some(x))
        print(f'  {name}:', dict(lost.most_common()))


def both(pairs):
    report(pairs)
    for p in pairs:
        for g in p['games']:
            for t in g['turns']:
                t['tricks'] = [x for x in t['tricks'] if x['best'] != 0]
    report(pairs, 'without the dead level ones (best score exactly 0), where almost anything is real and the same offer comes back every turn')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--nodes', type=int, default=50000)
    ap.add_argument('--theirs', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out')
    ap.add_argument('--sum', nargs='+')
    a = ap.parse_args()
    if a.sum:
        both([p for f in a.sum for p in json.load(open(f, encoding='utf-8'))])
        raise SystemExit
    from makhos.measure.styles import starting_positions
    starts, end = starting_positions(1000, a.seed), time.time() + a.seconds
    order = np.random.default_rng(a.seed).permutation(len(starts))
    with concurrent.futures.ProcessPoolExecutor(a.workers, initializer=_init) as pool:
        pairs = [p for p in pool.map(pair, [(int(k), starts[k], a, end) for k in order]) if p]
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(pairs, open(a.out, 'w', encoding='utf-8'))
    both(pairs)
