"""
Write the evaluation in use as integers for the browser: python engine/export_net.py
For อาจารย์ศูนย์, who has a network of his own: python engine/export_net.py makhos/engine/weights/net_v7.npz master-net.bin
Integers give the same score on every device. Layout: struct Net in src/lib.rs.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from makhos.engine import alphabeta as ab  # noqa: E402

OUT = os.path.join(HERE, 'web', 'net.bin')


def integers():
    w1, b1, w2, b2, w3 = ab.load_net()
    q = lambda x, bits: np.rint(np.asarray(x, np.float64) * 2 ** bits).astype(np.int64)
    parts = [q(w1, 10), q(b1, 10), q(w2, 10), q(b2, 20), q(w3, 12), q(np.load(ab.BEST_WEIGHTS), 12)]
    types = [np.int16, np.int16, np.int16, np.int32, np.int32, np.int32]
    # Worst case on any board, so that nothing can overflow: at most 16 pieces, one per square
    rows = parts[0].reshape(4, 32, -1)
    for sign in (1, -1):
        most = np.sort(np.maximum((sign * rows).max(0), 0), axis=0)[-16:].sum(0) + np.abs(parts[1])
        assert most.max() < 2 ** 15, most.max()
    assert (np.abs(parts[2]).sum(1) * 1024 + np.abs(parts[3])).max() < 2 ** 31
    for p, t in zip(parts, types):
        assert np.abs(p).max() <= np.iinfo(t).max
    return [p.astype(t) for p, t in zip(parts, types)]


if __name__ == '__main__':
    if len(sys.argv) == 3:  # wider networks and experts: the layout of makhos/learn/fast.py
        from makhos.learn import fast
        with open(os.path.join(HERE, 'web', sys.argv[2]), 'wb') as f:
            print(f.write(fast.integers(sys.argv[1])), 'bytes')
        sys.exit()
    parts = integers()
    assert parts[0].shape in ((128, 512), (128, 1024))
    with open(OUT, 'wb') as f:
        for p in parts + [ab.ZOBRIST]:
            f.write(np.ascontiguousarray(p).tobytes())
    print(os.path.getsize(OUT), 'bytes')
