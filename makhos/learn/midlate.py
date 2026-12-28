"""
Start positions for training the mid-late game: boards from backward search plus as many ordinary self-play boards with 8 to 14 pieces.

    python -m makhos.learn.backward --minutes 15 --workers 6
    python -m makhos.learn.midlate
    python -m makhos.learn.nnue data --starts data/midlate_starts.npz ...
"""
import argparse
import glob
import os

import numpy as np

from makhos.paths import DATA, GAMES
from makhos.learn.backward import STARTS

FEWEST, MOST = 8, 14
PER_FILE = 6000  # boards taken from each file of games, so that no round dominates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(DATA, 'midlate_starts.npz'))
    out = ap.parse_args().out
    rng, back, usual = np.random.default_rng(7), np.load(STARTS)['boards'], []
    for f in sorted(glob.glob(os.path.join(GAMES, '*.npz'))):
        b = np.load(f)['boards']
        pieces = np.count_nonzero(b, axis=1)
        b = b[(pieces >= FEWEST) & (pieces <= MOST)]
        usual.append(b[rng.choice(len(b), min(len(b), PER_FILE), replace=False)])
    usual = np.unique(np.concatenate(usual), axis=0)
    usual = usual[rng.permutation(len(usual))[:len(back)]]
    np.savez_compressed(out, boards=np.concatenate([back, usual]))
    print(f'{len(back):,} backward + {len(usual):,} mid-late boards')


if __name__ == '__main__':
    main()
