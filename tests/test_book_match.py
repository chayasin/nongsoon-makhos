"""The match that measures the opening book, with engines that need no network."""
import random

import numpy as np

from makhos.learn import book
from makhos.measure import book_match as bm


class Engine:
    """Plays the first legal move; the pieces decide in the end."""

    def __init__(self):
        self.asked = 0

    def reset(self):
        pass

    def search(self, board, nodes, previous=()):
        self.asked += 1
        outs, acts = np.zeros((bm.tb.MAX_MOVES, 32), np.int8), np.zeros(bm.tb.MAX_MOVES, np.int64)
        bm.tb.generate(board, outs, acts)
        return int(acts[0]), 0 if np.count_nonzero(board) > 8 else 3000


class First:
    """A book that knows only the position before its first move."""

    def __init__(self):
        self.seen = []

    def pick(self, board, rng):
        self.seen.append(board.copy())
        return (24 * 32 + 21, 5) if np.count_nonzero(board) == 16 and (board == book.start()).all() else None


def test_only_the_side_with_the_book_asks_it():
    with_book, without, b = Engine(), Engine(), First()
    result, used, group, plies = bm.play(with_book, without, b, True, 100, random.Random(0))
    assert used == 1 and result in (-1, 0, 1)
    assert (b.seen[0] == book.start()).all() and all(len(x) == 32 for x in b.seen)
    b = First()
    result, used, _, _ = bm.play(with_book, without, b, False, 100, random.Random(0))
    assert used == 0 and not any((x == book.start()).all() for x in b.seen)  # it is second, so it never sees the start


def test_equal_games_count_as_one():
    same = [[1, 3, 'a', 60, 1]] * 100
    other = [[-1, 3, str(k), 60, 1] for k in range(100)]
    s, m, n = bm.summary(same + other)
    assert s == 0.5 and n == 101
    assert m > 1.96 * 0.5 / 200 ** 0.5 * 5  # far less certain than 200 separate games
