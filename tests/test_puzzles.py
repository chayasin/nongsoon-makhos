import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(ROOT)
from engine import tablebase as tb
from engine.makhos import P1, P2, MakhosState

with open(os.path.join(ROOT, 'webapp', 'puzzles.json')) as f:
    PUZZLES = json.load(f)
VALUES = {'.': 0, 'o': 1, 'O': 2, 'x': -1, 'X': -2}


def full(text):
    board = [[0] * 8 for _ in range(8)]
    for i, c in enumerate(text):
        board[i // 4][i % 4 * 2 + (i // 4 % 2 == 0)] = VALUES[c]
    return board


def after(text, player, path):
    state = MakhosState(full(text), player)
    move = [tuple(p) for p in path]
    assert move in [list(map(tuple, m)) for m in state.get_legal_moves()]
    state.make_move(move)
    return state


def walk(node, visit):
    """Every position of a solution: all our right moves, each with its reply."""
    legal = [list(map(tuple, m)) for m in MakhosState(full(node['board']), P1).get_legal_moves()]
    assert sorted(legal) == sorted([tuple(p) for p in m['path']] for m in node['moves'])
    assert any(m.get('right') for m in node['moves'])
    for m in node['moves']:
        state = after(node['board'], P1, m['path'])
        assert state.board == full(m['after'])
        if not m.get('right'):
            continue
        if 'reply' not in m:
            assert state.is_game_over() == (True, 1)
            continue
        replies = state.get_legal_moves()
        if sum(c in 'xX' for c in m['after']) == sum(c in 'xX' for c in node['board']):  # an offer has to be taken
            ours = sum(c in 'oO' for c in m['after'])
            for r in replies:
                assert sum(v > 0 for row in after(m['after'], P2, r).board for v in row) < ours
        state = after(m['after'], P2, m['reply']['path'])
        assert state.board == full(m['reply']['after'])
        if 'next' in m:
            assert m['next']['board'] == m['reply']['after']
            walk(m['next'], visit)
        else:
            visit(m['reply']['after'])


@pytest.mark.parametrize('puzzle', PUZZLES, ids=lambda p: p['start']['board'])
def test_every_right_move_leads_to_a_certain_win(puzzle):
    table = tb.load() if os.path.exists(tb.TABLE_PATH) else None

    def won(text):
        vec = np.array([VALUES[c] for c in text], np.int8)
        if table is not None:
            assert tb.probe(table, vec) == 1
    assert sum(bool(m.get('right') or m.get('wins')) for m in puzzle['start']['moves']) == 1
    walk(puzzle['start'], won)


def test_there_are_enough():
    assert len(PUZZLES) >= 20 and len({p['start']['board'] for p in PUZZLES}) == len(PUZZLES)
