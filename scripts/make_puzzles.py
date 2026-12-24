"""
Make webapp/puzzles.json from the sacrifice chains found by play/chains.py.

    python -m play.chains forward --seconds 240 && python -m play.chains backward --seconds 420
    python scripts/make_puzzles.py

A puzzle is kept only if exactly one first move forces the win and the engine finds no other winning first move.
The file holds the whole solution: every right move, the defence that lasts longest, and other winning moves.
"""
import concurrent.futures
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from engine import tablebase as tb
from engine.alphabeta import DECIDED, AlphaBeta
from engine.makhos import P1, MakhosState
from play.board import moves, play
from play.chains import LIMIT, MAX_OFFERS, _can_capture, _solve, edge

WANTED = {2: 8, 3: 8, 4: 7, 5: 5, 6: 4, 7: 1}  # puzzles by number of pieces given
NODES = 50000
SIGNS = {0: '.', 1: 'o', 2: 'O', -1: 'x', -2: 'X'}
_g = {}


def start():
    _g.update(engine=AlphaBeta(), table=tb.load(), known={})


def text(vec):
    return ''.join(SIGNS[int(v)] for v in vec)


def state_of(vec):
    board = [[0] * 8 for _ in range(8)]
    for i, v in enumerate(vec):
        board[i // 4][i % 4 * 2 + (i // 4 % 2 == 0)] = int(v)
    return MakhosState(board, P1)


def flip(path):
    return [[7 - r, 7 - c] for r, c in path]


def solve(board, mine, offers, given):
    return int(_solve(_g['table'], np.ascontiguousarray(board), mine, offers, given, np.array([LIMIT])))


def node(board, offers, given):
    key = (board.tobytes(), offers, given)
    if key not in _g['known']:
        _g['known'][key] = _node(board, offers, given)
    return _g['known'][key]


def _node(board, offers, given):
    """The position with us to move, or None when it is solved."""
    pieces = np.count_nonzero(board)
    outs, _ = moves(board)
    if len(outs) == 0:
        raise ValueError('we have no move')
    if pieces <= tb.MAX_PIECES and solve(board, True, offers, given) <= given:
        return None
    capture = np.count_nonzero(outs[0]) < pieces
    state, options = state_of(board), []
    for out in outs:
        path, child = play(state, out)[0], -out[::-1]
        entry = {'path': [list(p) for p in path], 'after': text(out)}
        left = offers - (not capture)
        if left >= 0 and (capture or _can_capture(child)) and solve(child, False, left, given) >= 0:
            entry['right'] = True
            replies = []
            for r in moves(child)[0]:
                lost, after = pieces_of(child) - pieces_of(r), -r[::-1]
                following = node(after, left, given + lost)
                replies.append((length(following), given + lost, len(replies), r, after, following))
            if replies:
                _, _, _, r, after, following = max(replies, key=lambda x: x[:3])
                entry['reply'] = {'path': flip(play(state_of(child), r)[0]), 'after': text(after)}
                if following:
                    entry['next'] = following
        elif len(moves(child)[0]) == 0:
            entry['right'] = True
        else:
            _g['engine'].reset()
            if -_g['engine'].search(child, max_nodes=NODES)[1] > DECIDED:
                entry['wins'] = True  # it wins too, but not by force from here
        options.append(entry)
    return {'board': text(board), 'moves': options}


def pieces_of(board):
    return int(np.count_nonzero(board))


def length(n):
    return 0 if n is None else 1 + max((length(m.get('next')) for m in n['moves'] if m.get('right')), default=0)


def only_move(board):
    """Whether exactly one first move wins, by force or otherwise."""
    wins = 0
    for out in moves(board)[0]:
        child = -out[::-1]
        won = _can_capture(child) and solve(child, False, MAX_OFFERS - 1, 0) >= 0
        if not won:
            _g['engine'].reset()
            won = -_g['engine'].search(child, max_nodes=3 * NODES)[1] > DECIDED
        wins += won
        if wins > 1:
            return False
    return wins == 1


def puzzle(job):
    given, vec = job
    _g['known'] = {}
    if not only_move(np.array(vec, np.int8)):
        return None
    try:
        root = node(np.array(vec, np.int8), MAX_OFFERS, 0)
    except (ValueError, RecursionError):
        return None
    if root is None or sum(bool(m.get('right') or m.get('wins')) for m in root['moves']) != 1 or length(root) < 2:
        return None
    return {'given': given, 'edge': edge(np.array(vec)), 'moves': length(root), 'start': root}


def main():
    chains = []
    for way in ('forward', 'backward'):
        with open(os.path.join(ROOT, 'data', f'chains_{way}.json')) as f:
            chains += [(g, b) for g, b in json.load(f)]
    found = {g: [] for g in WANTED}
    with concurrent.futures.ProcessPoolExecutor(3, initializer=start) as pool:
        for g, n in WANTED.items():
            jobs = sorted((c for c in chains if c[0] == g), key=lambda c: edge(np.array(c[1])))
            for k in range(0, len(jobs), 6):
                for p in pool.map(puzzle, jobs[k:k + 6]):
                    # not two that differ by a piece or two
                    if p and len(found[g]) < n and all(sum(x != y for x, y in zip(p['start']['board'], q['start']['board'])) > 6
                                                       for qs in found.values() for q in qs):
                        found[g].append(p)
                if len(found[g]) >= n:
                    break
            print(g, 'given:', len(found[g]), 'puzzles', flush=True)
    puzzles = [p for g in sorted(found) for p in sorted(found[g], key=lambda p: p['moves'])]
    path = os.path.join(ROOT, 'webapp', 'puzzles.json')
    with open(path, 'w') as f:
        json.dump(puzzles, f, separators=(',', ':'))
    print({g: len(v) for g, v in found.items()}, len(puzzles), 'puzzles,', os.path.getsize(path) // 1024, 'KB')


if __name__ == '__main__':
    main()
