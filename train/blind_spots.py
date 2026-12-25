"""
Start positions the engine misjudged: level material, 8 to 14 pieces, a search score near zero, and yet the game was lost.

    python -m train.blind_spots
    python -m train.nnue data --starts data/blind_starts.npz ...

A twentieth is kept apart in data/blind_test.npz, to measure new networks on.
"""
import glob
import os

import numpy as np

from train.nnue import DATA

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
NEAR = 60  # search score that looks about level
FEWEST, MOST = 8, 14


def pick(boards, scores, results):
    """Rows that looked about level and were lost by one side; material counts a king as three men."""
    pieces = np.count_nonzero(boards, axis=1)
    men = (boards == 1).sum(1) - (boards == -1).sum(1) + 3 * ((boards == 2).sum(1) - (boards == -2).sum(1))
    return (pieces >= FEWEST) & (pieces <= MOST) & (men == 0) & (np.abs(scores) <= NEAR) & (results != 0)


def main():
    found = []
    for f in sorted(glob.glob(os.path.join(DATA, '*.npz'))):
        d = np.load(f)
        boards, games = d['boards'], d['games']
        rows = np.flatnonzero(pick(boards, d['scores'], d['results']))
        # the last such moment of each game: closest to where it was decided
        last = np.append(games[rows][1:] != games[rows][:-1], True) if len(rows) else []
        found.append(boards[rows[last]])
    found = np.unique(np.concatenate(found), axis=0)
    found = found[np.random.default_rng(8).permutation(len(found))]
    test = len(found) // 20
    np.savez_compressed(os.path.join(ROOT, 'data', 'blind_test.npz'), boards=found[:test])
    np.savez_compressed(os.path.join(ROOT, 'data', 'blind_starts.npz'), boards=found[test:])
    print(f'{len(found) - test:,} starts and {test:,} kept for testing')


if __name__ == '__main__':
    main()
