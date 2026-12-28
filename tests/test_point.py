"""What a quiet เซ่น is for: makhos/play/point.py"""
import json

import numpy as np

from makhos.engine.alphabeta import AlphaBeta
from makhos.play.board import moves
from makhos.play.point import _free_man, point_of


def board(**at):
    b = np.zeros(32, np.int8)
    for name, squares in at.items():
        b[[s - 1 for s in squares]] = {'men': 1, 'kings': 2, 'theirs': -1, 'their_kings': -2}[name]
    return b


def test_a_man_given_for_a_king():
    b = board(men=[12, 20, 28], theirs=[7, 1, 22])  # 12-8 is a gift that pulls nobody away; any move that is taken will do for the count
    outs, acts = moves(b)
    for out in outs:
        why, ply, line = point_of(AlphaBeta(), b, out, nodes=3000)
        assert why in ('won back', 'king', 'way free', 'block', None) and (ply is None) == (why is None)
        assert line[0]['by'] == 'ours' and all(x['by'] != y['by'] for x, y in zip(line, line[1:]))
        json.dumps(line)
        if why == 'king':
            assert 2 in line[-1]['board'] or 2 in line[-2]['board']


def test_the_way_is_free():
    assert _free_man(board(men=[12], theirs=[1, 30]))  # nobody near
    assert not _free_man(board(men=[12], theirs=[4]))  # one stands in front
    assert not _free_man(board(men=[12], theirs=[30], their_kings=[25]))  # a king may come back
    assert not _free_man(board(men=[24], theirs=[30]))  # still far away
