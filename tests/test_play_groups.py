"""A bonus for moves that build a group with a trick in it. Off by default."""
import numpy as np

from makhos.engine.alphabeta import AlphaBeta
from makhos.engine.rules import P1, MakhosState
from makhos.learn import groups as G
from makhos.play import groups, sen, styles
from makhos.play.board import to_vector


def board_of(family):
    """A board on which a group of this family stands: what it asks for, the rest empty."""
    for f, a, c, mask, _ in G.load(groups.FILE):
        b = np.where(mask & G.EMPTY, 0, np.where(mask & G.OURS, 1, -1)).astype(np.int8)
        b[a], b[c] = 1, 0
        if f == family and groups._quiet(b) and G.works(b, a, c, G.NEED[f]):
            return b
    raise AssertionError('none')


def test_a_group_is_worth_more_the_bigger_its_trick():
    values = [groups.value(board_of(f)) for f in (0, 2)]
    assert 0 < values[0] < values[1] == 1
    assert groups.value(to_vector(MakhosState().board, P1)) == 0


def test_the_start_promises_nothing():
    board = to_vector(MakhosState().board, P1)
    assert groups.promise(AlphaBeta(), board) == 0


def test_off_by_default_and_within_its_price(monkeypatch):
    asked = []
    monkeypatch.setattr(groups, 'promise', lambda engine, out: asked.append(out.tobytes()) or float(len(set(asked)) == 2))
    quiet = dict(sen=None, steer=0.0)
    styles.choose(MakhosState(), styles.get_style('trickster', **quiet), AlphaBeta(), nodes=2000)
    assert not asked
    d = styles.choose(MakhosState(), styles.get_style('trickster', groups=500, **quiet), AlphaBeta(), nodes=2000)
    assert d.reason == 'group' and asked


def test_the_point_of_a_sacrifice():
    before, now = np.zeros(32, np.int8), np.zeros(32, np.int8)
    before[[20, 28]], before[[4, 5, 12]] = 1, -1
    now[20], now[[0, 28]] = 1, -1
    assert sen._point(before, now, True) in ('block', None)
    now[:] = 0
    now[12], now[[24, 25, 26]] = 1, -1
    assert sen._free(now) and not sen._free(before) and sen._point(before, now, True) == 'free'
    now[0] = 2
    assert sen._point(before, now, True) == 'king'
