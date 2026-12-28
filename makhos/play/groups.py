"""
Building the groups of pieces that make a trick possible (makhos/learn/groups.py, lab note 44): a man goes where a trick stands at our next turn.

    promise(engine, out)    how likely that is after our move to `out`, and how big the trick: 1 is a certain ร่ม

The opponent is taken to choose among the answers that look about as good to a short search.
"""
import os

import numba as nb
import numpy as np

from makhos.learn import groups as G
from makhos.paths import WEIGHTS
from makhos.play.board import moves

FILE = os.path.join(WEIGHTS, 'groups.npz')
WORTH = 0.3, 0.7, 1.0  # by family: give 1 and take 2, which everybody sees; give more; ทิ้งร่ม
EQUAL = 10  # score within which an answer is as good as the best
LOOK = 2000  # positions for all answers


class Known:
    """The groups in arrays, for one question: which stands here?"""

    def __init__(self, groups):
        self.family, self.start, self.to = (np.array([g[k] for g in groups], np.int64) for k in range(3))
        self.mask = np.array([g[3] for g in groups], np.int8).reshape(-1, 32)
        order = np.argsort(self.start, kind='stable')
        self.order, self.first = order, np.searchsorted(self.start[order], np.arange(33))

    def standing(self, board, family=-1):
        """Number of a group that stands on the quiet board and works, or -1."""
        return _standing(np.ascontiguousarray(board, np.int8), family, self.order, self.first, self.family, self.start, self.to, self.mask, G.NEED)


@nb.njit
def _standing(b, family, order, first, fams, start, to, masks, needs):
    for a in range(4, 32):
        if b[a] != 1:
            continue
        for k in order[first[a]:first[a + 1]]:
            if family >= 0 and fams[k] != family or b[to[k]] != 0:
                continue
            for i in range(32):
                if not masks[k, i] & G._bit(b[i]) or b[i] == 2 or b[i] == -2:
                    break
            else:
                if G.works(b, a, to[k], needs[fams[k]]):
                    return k
    return -1


@nb.njit
def _quiet(b):
    for i in range(32):
        if b[i] == 2 or b[i] == -2:
            return False
    return not G.can_take(b)


_known = None


def known():
    global _known
    if _known is None:
        _known = Known(G.load(FILE))
    return _known


def value(board):
    """Worth of the best trick of a known group on this board of ours."""
    if not _quiet(board):
        return 0.0
    return next((WORTH[f] for f in (2, 1, 0) if known().standing(board, f) >= 0), 0.0)


def promise(engine, out):
    theirs = np.ascontiguousarray(-out[::-1])
    outs, acts = moves(theirs)
    if len(acts) == 0:
        return 0.0
    values = np.array([value(np.ascontiguousarray(-o[::-1])) for o in outs])
    if len(acts) == 1 or not values.any():
        return float(values.mean())
    scores = np.asarray(engine.analyse(theirs, max_nodes=LOOK)[1])
    return float(values[scores >= scores.max() - EQUAL].mean())
