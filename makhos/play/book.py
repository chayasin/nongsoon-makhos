"""
The opening book of makhos/learn/book.py for Master. Off unless it is given:

    choose(state, 'master', engine, book=Book('data/book.json'))

It holds positions seen by the side to move and, for each, the moves within a few points of the best. A better move is played more often.
"""
import json
import math
import random

SCALE = 4  # a move this many points worse is played e times less often


class Book:
    def __init__(self, path):
        with open(path, encoding='utf-8') as f:
            self.moves = json.load(f)['moves']

    def choices(self, board):
        """[(action, score)], or [] if the book does not know the position."""
        return [tuple(m) for m in self.moves.get(position(board), ())]

    def pick(self, board, rng=None):
        """(action, score) or None."""
        found = self.choices(board)
        if not found:
            return None
        best = max(s for _, s in found)
        return (rng or random).choices(found, [math.exp((s - best) / SCALE) for _, s in found])[0]


def position(board):
    return ''.join(str(int(x) + 2) for x in board)
