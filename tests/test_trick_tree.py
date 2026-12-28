"""Tricks with every answer: makhos/play/trick_tree.py"""
import numpy as np

from makhos.engine.alphabeta import AlphaBeta
from makhos.play.board import moves
from makhos.play.sacrifice import can_capture
from makhos.play.trick_tree import check, gives_away, grade, lines, look_at, says, tree, turned

# Three men given, then three taken at once. The last capture may end on two squares: one wins, the other gives it all away.
BOARD = np.array([-1, 0, -1, 0, 0, -1, -1, -1, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, -1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1], np.int8)
FIRST = 13 * 32 + 9  # 14-10


def play(board, text):
    """The steps of a line written as '14-10 6x15 ...'."""
    steps, now = [], board
    for i, word in enumerate(text.split()):
        a, b = (int(x) - 1 for x in word.replace('x', '-').split('-'))
        view = now if i % 2 == 0 else turned(now)
        act = a * 32 + b if i % 2 == 0 else (31 - a) * 32 + 31 - b
        outs, acts = moves(view)
        out = outs[int(np.flatnonzero(acts == act)[0])]
        now = out if i % 2 == 0 else turned(out)
        steps.append(dict(by='theirs' if i % 2 else 'ours', takes=[1] * int((view < 0).sum() - (out < 0).sum()), board=now.tolist()))
    return steps


def test_a_line_that_gives_the_win_away():
    engine, start = AlphaBeta(), '14-10 6x15 20-16 11x20 30-25 21x30 31-26 30x23 '
    found, _ = check(engine, BOARD, play(BOARD, start + '27x4'), 40000)
    i, best, shown, better = found[-1]
    assert i == 8 and gives_away(best, shown) and better.startswith('27x2')
    found, _ = check(engine, BOARD, play(BOARD, start + '27x2'), 40000)
    assert not gives_away(*found[-1][1:3])


def test_every_capture_is_there():
    engine = AlphaBeta()
    node = tree(engine, BOARD, FIRST, nodes=20000)

    def look(node):
        now = turned(np.array(node['board'], np.int8))
        outs = moves(now)[0]
        assert node['score'] <= node['best']
        if node['replies'] and can_capture(now):
            assert sorted(r['board'] for r in node['replies']) == sorted(turned(o).tolist() for o in outs)
        assert all(r['choices'] == len(outs) for r in node['replies'])
        return 1 + sum(look(r['next']) for r in node['replies'] if r['next'])
    assert look(node) >= 3
    ways = list(lines(node))
    assert all(w[0] is node and says(w).startswith('14-10') for w in ways)
    assert max(look_at(w)['biggest'] for w in ways) >= 2


def test_grades():
    assert [grade(x) for x in (19950, 80, 10, -10, -80, -19950)] == [2, 1, 0, 0, -1, -2]
    assert gives_away(19950, 300) and gives_away(150, 0) and not gives_away(70, 50) and not gives_away(300, 200)
