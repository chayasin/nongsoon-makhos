"""
Cool search: not "which move wins?" but "which move leads to something beautiful?".

Ordinary search is minimax over scores. This one asks for the beauty we can expect:

    beauty of a trick     minimax over the forced captures: we want it beautiful, the opponent takes the way that spoils it most
    our turn              the trick that is there now, or else DISCOUNT * the best of our good moves
    the opponent's turn   average over the answers, each as likely as it looks natural

An answer looks natural if it is good at a glance: one move, then captures only. A glance does not see our next offer, so a
trap that looks like a good move counts as likely, and one that only a blunder allows counts for little.
Everything is compiled, and positions reached in different ways are looked at once.
"""
import math

import numba as nb
import numpy as np

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import evaluate, hash_board
from makhos.play.sacrifice import KING_VALUE

DEPTH = 40  # half-moves of buffers
LINE = 12  # half-moves of one trick
OFFERS = 4  # sacrifices in one trick
LIMIT = 3000  # positions looked at for the tricks of one board
DISCOUNT = 0.85  # beauty one turn later counts this much
NATURAL = 25.0  # an answer this much worse at a glance is e times less likely
OURS, THEIRS = 4, 5  # moves followed on each side
CLOSE = 25  # and ours may look at most this much worse than the best
SLACK = 25  # the position after a trick may be scored this much lower than before it
BITS = 16

_outs, _acts = np.zeros((DEPTH, tb.MAX_MOVES, 32), np.int8), np.zeros((DEPTH, tb.MAX_MOVES), np.int64)


@nb.njit
def _turn(out, into):
    for i in range(32):
        into[i] = -out[31 - i]


@nb.njit
def _count(board):
    """(their pieces, material for the side to move)"""
    theirs, material = 0, 0
    for i in range(32):
        p = board[i]
        if p > 0:
            material += 1 if p == 1 else KING_VALUE
        elif p < 0:
            theirs += 1
            material -= 1 if p == -1 else KING_VALUE
    return theirs, material


@nb.njit
def _end(board, mine, floor, net, given, big, caught, weights, eval_net):
    """Worth of a finished line for us: beauty if it cost neither material nor the position, else how much it cost."""
    if net < 0:
        return -100.0 + net
    if given and (evaluate(board, weights, eval_net) if mine else -evaluate(board, weights, eval_net)) < floor:
        return -50.0
    if given == 0 or (big < 2 and not caught):
        return 0.0
    return 2.0 * max(0, big - 1) + given + 4.0 * caught


@nb.njit
def _line(board, mine, start, given, big, king, caught, offers, ply, outs, acts, left, floor, weights, eval_net):
    """Minimax over offers and captures. king: square, seen by us, of a king they made by capturing in this line, or -1."""
    left[0] -= 1
    out = outs[ply]
    theirs, material = _count(board)
    net = (material if mine else -material) - start
    if ply >= DEPTH - 1 or left[0] < 0:
        return _end(board, mine, floor, net, given, big, caught, weights, eval_net)
    n = tb.generate(board, out, acts[ply])
    if n == 0:
        return -200.0 if mine else 5.0 + 2.0 * max(0, big - 1) + given + 4.0 * caught
    takes = theirs - _count(out[0])[0]
    child = np.empty(32, np.int8)
    if mine:
        best = -1000.0 if takes else _end(board, mine, floor, net, given, big, caught, weights, eval_net)  # without a capture we may stop here
        if not takes and offers == 0:
            return best
        for i in range(n):
            took = theirs - _count(out[i])[0] if takes else 0
            _turn(out[i], child)
            if not takes and not _must_take(child, ply + 1, outs, acts):
                continue
            hit = king >= 0 and out[i, king] == 0
            s = _line(child, False, start, given, max(big, took), -1 if hit else king, caught or hit,
                      offers - (not takes), ply + 1, outs, acts, left, floor, weights, eval_net)
            best = max(best, s)
        return best
    if not takes:
        return _end(board, mine, floor, net, given, big, caught, weights, eval_net)
    worst = 1000.0
    for i in range(n):
        now = king
        moved = king >= 0 and out[i, 31 - king] != 2
        if king < 0 or moved:
            for j in range(32):
                if out[i, j] == 2 and board[j] != 2 and (moved or board[j] == 0):
                    now = 31 - j
        if now >= 0 and king < 0 and not _crowned(board, out[i]):
            now = -1  # an old king that only moved
        took = theirs - _count(out[i])[0]
        _turn(out[i], child)
        worst = min(worst, _line(child, True, start, given + took, big, now, caught, offers, ply + 1, outs, acts, left, floor, weights, eval_net))
    return worst


@nb.njit
def _crowned(before, after):
    a = b = 0
    for i in range(32):
        a += before[i] == 2
        b += after[i] == 2
    return b > a


@nb.njit
def _must_take(board, ply, outs, acts):
    n = tb.generate(board, outs[ply], acts[ply])
    return n > 0 and _count(outs[ply][0])[0] < _count(board)[0]


@nb.njit
def _tricks(board, ply, outs, acts, found, weights, eval_net):
    """Beauty of every move (0: no trick) into found; returns the best. Nothing when we have to capture."""
    n = tb.generate(board, outs[ply], acts[ply])
    found[:] = 0
    theirs, start = _count(board)
    if n < 2 or _count(outs[ply][0])[0] < theirs:
        return 0.0
    child, left, best = np.empty(32, np.int8), np.zeros(1, np.int64), 0.0
    floor = evaluate(board, weights, eval_net) - SLACK
    for i in range(n):
        _turn(outs[ply][i], child)
        if _must_take(child, ply + 1, outs, acts):
            crowned = KING_VALUE - 1 if _crowned(board, outs[ply][i]) else 0
            left[0] = LIMIT
            s = _line(child, False, start + crowned, 0, 0, -1, False, OFFERS - 1, ply + 1, outs, acts, left, floor, weights, eval_net)
            if left[0] >= 0 and s > 0:
                found[i] = s
                best = max(best, s)
    return best


@nb.njit
def _glance(board, alpha, beta, ply, outs, acts, weights, net):
    """Score with captures played out."""
    n = tb.generate(board, outs[ply], acts[ply])
    if n == 0:
        return -20000
    if ply >= DEPTH - 1 or _count(outs[ply][0])[0] == _count(board)[0]:
        return evaluate(board, weights, net)
    child = np.empty(32, np.int8)
    for i in range(n):
        _turn(outs[ply][i], child)
        alpha = max(alpha, -_glance(child, -beta, -alpha, ply + 1, outs, acts, weights, net))
        if alpha >= beta:
            break
    return alpha


@nb.njit
def _expect(board, mine, turns, ply, outs, acts, weights, net, keys, values):
    """Beauty to be expected from here; board seen by the side to move."""
    pieces = 0
    for i in range(32):
        pieces += board[i] != 0
    if pieces <= tb.MAX_PIECES or ply >= DEPTH - LINE - 2:
        return 0.0  # played exactly from there
    key = hash_board(board) ^ (turns * 2 + mine + 1) * 0x5851F42D4C957F2D
    slot = key & (len(keys) - 1)
    if keys[slot] == key:
        return values[slot]
    result = 0.0
    if mine:
        result = _tricks(board, ply, outs, acts, np.empty(tb.MAX_MOVES), weights, net)
    if result == 0 and turns > 0:
        n = tb.generate(board, outs[ply], acts[ply])
        child, scores = np.empty(32, np.int8), np.empty(n)
        for i in range(n):
            _turn(outs[ply][i], child)
            scores[i] = -_glance(child, -30000, 30000, ply + 1, outs, acts, weights, net)
        order = np.argsort(-scores)
        if mine:
            for i in order[:OURS]:
                if scores[i] >= scores[order[0]] - CLOSE:
                    _turn(outs[ply][i], child)
                    result = max(result, DISCOUNT * _expect(child, False, turns - 1, ply + 1, outs, acts, weights, net, keys, values))
        elif n:
            total = 0.0
            for i in range(n):
                total += math.exp((scores[i] - scores[order[0]]) / NATURAL)
            for i in order[:THEIRS]:
                p = math.exp((scores[i] - scores[order[0]]) / NATURAL) / total
                if p > 0.03:
                    _turn(outs[ply][i], child)
                    result += p * _expect(child, True, turns, ply + 1, outs, acts, weights, net, keys, values)
    keys[slot], values[slot] = key, result
    return result


def tricks(engine, board):
    """Beauty of each move in makhos.play.board.moves(board); 0 means that it starts no trick."""
    found = np.zeros(tb.MAX_MOVES)
    _tricks(np.ascontiguousarray(board, np.int8), 0, _outs, _acts, found, engine.weights, engine.net)
    return found[:tb.generate(np.ascontiguousarray(board, np.int8), _outs[0], _acts[0])].copy()


def expected(engine, outs, turns=3):
    """Beauty to be expected after each of our moves, given as boards after the move in our view."""
    keys, values = np.zeros(1 << BITS, np.int64), np.zeros(1 << BITS)
    return np.array([_expect(np.ascontiguousarray(-out[::-1], np.int8), False, turns - 1, 0, _outs, _acts, engine.weights, engine.net, keys, values)
                     for out in outs])
