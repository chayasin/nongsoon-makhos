"""
Tricks that start with an offer (docs/sacrifices.md).

    find()        shot: give a man so that the forced capture pulls the opponent into place, then take two or more in one move
    find_rom()    ทิ้งร่ม: let the opponent capture into a king, then take that king back
    find_grand()  several offers in a row, ending in a capture of three or more

    python -m play.umbrella --seconds 50      count them in self-play positions and check them with a deep search
"""
import argparse
import glob
import os
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

from play.board import moves
from play.sacrifice import KING_VALUE, can_capture

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MAX_LINE = 10  # half-moves of a ทิ้งร่ม
MAX_PULLS = 2  # further offers that pull the new king off the edge
MAX_CAPTURES = 6  # half-moves of forced captures looked at after the offer


@dataclass(frozen=True)
class Umbrella:
    given: int  # pieces lost before the big capture
    taken: int  # pieces taken by the big capture
    net: int  # material won when the captures end, in men
    crowned: bool  # the big capture ends with a new king

    @property
    def size(self):
        """How pretty it is, for choosing between several."""
        return self.taken + self.crowned + self.given / 2


def _material(board):
    return int((board == 1).sum() - (board == -1).sum() + KING_VALUE * ((board == 2).sum() - (board == -2).sum()))


def _follow(board, mine, given, big, left):
    """(net material for us, big capture) with the best captures of both sides; board is seen by the side to move."""
    outs, _ = moves(board)
    here = _material(board) * (1 if mine else -1)
    if len(outs) == 0:
        return (here + 100 if not mine else here - 100), big
    taken = (board < 0).sum() - (outs < 0).sum(1)
    if taken[0] == 0 or left == 0:
        return here, big
    results = []
    for out, n in zip(outs, taken):
        now = big
        if mine and n >= 2 and given and (big is None or n > big[1]):
            now = (given, int(n), bool((out == 2).sum() > (board == 2).sum()))
        results.append(_follow(-out[::-1], not mine, given + (0 if mine else int(n)), now, left - 1))
    return max(results, key=lambda r: (r[0], r[1] is not None)) if mine else min(results, key=lambda r: (r[0], r[1] is not None))


def find(board):
    """{index in moves(board): Umbrella}. The opponent takes the way that costs them least."""
    outs, _ = moves(board)
    if len(outs) == 0 or (outs[0] < 0).sum() < (board < 0).sum():
        return {}  # we have to capture ourselves
    start, found = _material(board), {}
    for i, out in enumerate(outs):
        reply = -out[::-1]
        if not can_capture(reply):
            continue
        net, big = _follow(reply, False, 0, None, MAX_CAPTURES)
        crowned_by_move = KING_VALUE - 1 if (out == 2).sum() > (board == 2).sum() else 0
        if big and net - start - crowned_by_move > 0:
            found[i] = Umbrella(big[0], big[1], net - start, big[2])
    return found


GRAND = 3  # pieces taken in one move that make a grand finale
GRAND_OFFERS = 4  # sacrifices in a row looked at
GRAND_NODES = 6000  # positions for one board


def find_grand(board, offers=GRAND_OFFERS, limit=GRAND_NODES):
    """
    {index in moves(board): Umbrella} for sacrifices, one after another, that end in taking at least GRAND
    pieces in one move, whichever way the opponent captures. The net is that of the line up to that capture.
    """
    left = [limit]

    def ours(b, offers, given):
        """(pieces taken in one move, pieces given before it) that we can force."""
        left[0] -= 1
        if left[0] < 0:
            return 0, 0
        outs, _ = moves(b)
        if len(outs) == 0:
            return 0, 0
        taken = (b < 0).sum() - (outs < 0).sum(1)
        best = (int(taken.max()), given) if taken[0] else (0, 0)
        if taken[0] or offers:
            for out in outs:
                if can_capture(-out[::-1]):
                    best = max(best, theirs(-out[::-1], offers - (not taken[0]), given))
        return best

    def theirs(b, offers, given):
        outs, _ = moves(b)
        return min(ours(-out[::-1], offers, given + int((b < 0).sum() - (out < 0).sum())) for out in outs)

    outs, _ = moves(board)
    if len(outs) < 2 or (outs[0] < 0).sum() < (board < 0).sum():
        return {}
    found = {}
    for i, out in enumerate(outs):
        reply = -out[::-1]
        if can_capture(reply):
            left[0] = limit // 2
            taken, given = theirs(reply, offers - 1, 0)
            if taken >= GRAND and left[0] >= 0 and taken > given:
                found[i] = Umbrella(given, taken, taken - given, False)
    return found


@dataclass(frozen=True)
class Rom:
    """A real ทิ้งร่ม: the forced capture makes the opponent a king, and we take that king back."""
    given: int  # pieces we lose on the way
    taken: int  # pieces we take, the new king included
    net: int  # material when the captures end, in men, compared with before the move

    @property
    def size(self):
        return self.taken + self.given / 2


def _rom(board, mine, given, taken, king, caught, left, offers):
    """
    (material for us, given, taken, caught) with the best captures of both sides; board is seen by the side to move.
    king: square, in our view, of a king the opponent got by capturing in this line, or -1.
    """
    outs, _ = moves(board)
    here = _material(board) * (1 if mine else -1)
    if len(outs) == 0:
        return here + (-100 if mine else 100), given, taken, caught
    n_taken = (board < 0).sum() - (outs < 0).sum(1)
    if n_taken[0] == 0 and mine and king >= 0 and offers and left:
        # a new king stands on the edge, where it cannot be jumped: only another offer pulls it out
        best = (here, given, taken, caught)
        for out in outs:
            reply = -out[::-1]
            if can_capture(reply):
                best = max(best, _rom(reply, False, given, taken, king, caught, left - 1, offers - 1), key=lambda r: (r[0], r[3]))
        return best
    if n_taken[0] == 0 or left == 0:
        return here, given, taken, caught
    results = []
    for out, n in zip(outs, n_taken):
        now, hit = king, caught
        if mine:
            if king >= 0 and out[king] == 0:  # the king is gone from its square: taken
                now, hit = -1, True
            results.append(_rom(-out[::-1], False, given, taken + int(n), now, hit, left - 1, offers))
        else:
            if king >= 0 and out[31 - king] != 2:  # that king itself captured and moved on
                now = 31 - int(np.flatnonzero((out == 2) & (board != 2))[0])
            elif (out == 2).sum() > (board == 2).sum():
                now = 31 - int(np.flatnonzero((out == 2) & (board != 2))[0])
            results.append(_rom(-out[::-1], True, given + int(n), taken, now, hit, left - 1, offers))
    return max(results, key=lambda r: (r[0], r[3])) if mine else min(results, key=lambda r: (r[0], r[3]))


def find_rom(board):
    """
    {index in moves(board): Rom}: moves that offer a piece so that the opponent captures into a king, which we then
    take back without losing material overall. The opponent takes the way that costs them least.
    """
    outs, _ = moves(board)
    if len(outs) == 0 or (outs[0] < 0).sum() < (board < 0).sum():
        return {}
    start, found = _material(board), {}
    for i, out in enumerate(outs):
        reply = -out[::-1]
        if not can_capture(reply):
            continue
        net, given, taken, caught = _rom(reply, False, 0, 0, -1, False, MAX_LINE, MAX_PULLS)
        crowned_by_move = KING_VALUE - 1 if (out == 2).sum() > (board == 2).sum() else 0
        if caught and net - start - crowned_by_move >= 0:
            found[i] = Rom(given, taken, net - start)
    return found


_net = None


def soon(boards):
    """
    Chance of a ทิ้งร่ม within the next few moves, from play/umbrella_net.npz (train/umbrella.py).
    boards: (n, 32) seen by the side to move; returns (n, 2): for the side to move, and for the other side.
    After our own move, look at the second column.
    """
    global _net
    if _net is None:
        with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'umbrella_net.npz')) as d:
            _net = [(d[f'w{i}'].T, d[f'b{i}']) for i in range(3)]
    b = np.asarray(boards).reshape(-1, 32)
    x = np.concatenate([b == 1, b == 2, b == -1, b == -2], 1).astype(np.float32)
    for i, (w, bias) in enumerate(_net):
        x = x @ w + bias
        if i < 2:
            x = np.maximum(x, 0)
    return 1 / (1 + np.exp(-x))


def main():
    from engine.alphabeta import DECIDED, AlphaBeta
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=50)
    ap.add_argument('--nodes', type=int, default=50000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    data = np.load(rng.choice(sorted(glob.glob(os.path.join(ROOT, 'data', 'nnue', '*.npz')))))
    boards = data['boards']
    engine, seen, hits, kinds, best, examples = AlphaBeta(), 0, 0, Counter(), 0, []
    drops, end = [], time.time() + args.seconds
    while time.time() < end:
        board = boards[rng.integers(len(boards))]
        if np.count_nonzero(board) <= 4:
            continue
        seen += 1
        found = find(board)
        if not found:
            continue
        hits += 1
        i = max(found, key=lambda k: found[k].size)
        kinds[(found[i].given, found[i].taken, found[i].crowned)] += 1
        engine.reset()
        _, scores, _, _ = engine.analyse(board, max_nodes=args.nodes)
        drops.append(int(scores.max() - scores[i]))
        best += drops[-1] == 0
        if drops[-1] == 0 and scores[i] < DECIDED and len(examples) < 5:
            examples.append((board.tolist(), moves(board)[1][i], found[i], int(scores[i])))
    print(f"{seen} positions, {hits} with a ทิ้งร่ม ({hits / max(1, seen):.2%})")
    print("(given, taken at once, new king):", kinds.most_common(10))
    if drops:
        print(f"best move in {best / hits:.0%}; within 20 points of the best in {np.mean(np.array(drops) <= 20):.0%}")
    for e in examples:
        print(e)


if __name__ == '__main__':
    main()
