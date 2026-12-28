"""
What the 6-piece endgame table says about the positions of the training data.

Network and teacher only estimate these positions; the table knows them. `python -m makhos.learn.nnue fit --exact` learns from it.
"""
import os

import numba as nb
import numpy as np

from makhos.engine.tablebase6 import PATH, file_of, locate


@nb.njit
def _places(boards, rows, out):
    for k in range(len(rows)):
        out[k] = locate(boards[rows[k]], False)


def results(boards, folder=PATH):
    """1 for a won, 0 for a drawn, -1 for a lost position of the side to move, 9 where the board has not 6 pieces."""
    out = np.full(len(boards), 9, np.int8)
    six = np.flatnonzero(np.count_nonzero(boards, axis=1) == 6)
    if not len(six):
        return out
    kinds = np.stack([(boards[six] == p).sum(1) for p in (1, 2, -1, -2)], 1)
    for kind in np.unique(kinds, axis=0):
        rows = six[(kinds == kind).all(1)]
        if not kind[:2].any() or not kind[2:].any():
            out[rows] = 1 if kind[:2].any() else -1  # one side has nothing left
            continue
        places = np.empty(len(rows), np.int64)
        _places(boards, rows, places)
        stored = np.load(file_of(folder, tuple(int(x) for x in kind)), mmap_mode='r')
        order = np.argsort(places)  # the file is read once from front to back
        found = np.empty(len(rows), stored.dtype)
        found[order] = stored[places[order]]
        if (found == np.iinfo(stored.dtype).max).any():
            raise ValueError('a position of the data is impossible in the table')
        out[rows] = np.sign(found)
    return out
