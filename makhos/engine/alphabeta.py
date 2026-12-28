"""
Deep alpha-beta search for Makhos, on the numba rules in makhos/engine/tablebase.py.

Iterative deepening, transposition table, reduced search of unpromising moves, forced captures
searched to the end, and exact tablebase results. The evaluation is a table of piece values per square plus a small network.
Boards are 32-vectors from the side to move. The 50-ply draw rule is not searched.
"""
import os
import threading

import numba as nb
import numpy as np

from makhos.paths import WEIGHTS
from makhos.engine import tablebase as tb

WIN = 20000
DECIDED = 15000
MAX_PLY = 96
TT_BITS = 20
REDUCE_AFTER = 2  # moves searched to full depth before later ones are reduced
# Current best evaluation. Replace it only with one that wins a match (makhos/learn/tune_eval.py).
BEST_WEIGHTS = os.path.join(WEIGHTS, 'eval_v1.npy')
BEST_NET = os.path.join(WEIGHTS, 'net_v6.npz')  # from makhos/learn/nnue.py
_rng = np.random.default_rng(12345)
ZOBRIST = _rng.integers(1, 2 ** 63 - 1, size=(32, 5), dtype=np.int64)


@nb.njit(cache=True)
def hash_board(board):
    h = np.int64(0)
    for i in range(32):
        if board[i]:
            h ^= ZOBRIST[i, board[i] + 2]
    return h


def hand_weights():
    """
    Evaluation table [phase, piece, square], in hundredths of a man, for the side moving up.
    Phase 0 is a full board, phase 1 an empty one; piece 0 is a man, 1 a king.
    """
    w = np.zeros((2, 2, 32), np.float32)
    rows = np.arange(32) // 4
    w[:, 0] = 100 + 3 * (7 - rows) + 8 * (rows == 7)
    w[:, 1] = 300
    return w


@nb.njit(cache=True)
def evaluate_table(board, weights):
    full, empty, pieces = 0.0, 0.0, 0
    for i in range(32):
        p = board[i]
        if p > 0:
            full += weights[0, p - 1, i]
            empty += weights[1, p - 1, i]
            pieces += 1
        elif p < 0:
            full -= weights[0, -p - 1, 31 - i]
            empty -= weights[1, -p - 1, 31 - i]
            pieces += 1
    return int(round((full * pieces + empty * (16 - pieces)) / 16))


def load_net(path=BEST_NET):
    d = np.load(path)
    return tuple(np.ascontiguousarray(d[k].T if k == 'w2' else d[k], np.float32) for k in ('w1', 'b1', 'w2', 'b2', 'w3'))


def empty_net():
    """Network arrays of size zero: the evaluation is then the table alone."""
    f = np.float32
    return np.zeros((128, 0), f), np.zeros(0, f), np.zeros((16, 0), f), np.zeros(16, f), np.zeros(16, f)


PHASES = 4  # by pieces left: up to 7, 8-9, 10-12, 13-16


@nb.njit(cache=True)
def expert_of(pieces, king, experts):
    """Which small output network judges a position. experts: 1, 4 (one per phase) or 8 (again for boards with a king)."""
    if experts == 1:
        return 0
    phase = (pieces > 7) + (pieces > 9) + (pieces > 12)
    return phase + PHASES * (experts == 8 and king)


@nb.njit(cache=True, fastmath=True)
def evaluate(board, weights, net):
    """net: w1, b1 shared by all positions, then w2, b2, w3 with 16 rows for each expert; only one expert is computed."""
    score = evaluate_table(board, weights)
    w1, b1, w2, b2, w3 = net
    hidden = len(b1)
    if hidden == 0:
        return score
    # Same sums as the plain formula, in an order the processor likes: four rows per sweep, then long dot products
    # without a branch per neuron. Five times faster than skipping the neurons that are zero.
    rows, n, king = np.empty(32, np.int64), 0, False
    for i in range(32):
        p = board[i]
        if p != 0:
            rows[n] = (p - 1 if p > 0 else 1 - p) * 32 + i
            n += 1
            king |= p == 2 or p == -2
    a = np.empty(hidden, np.float32)
    a[:] = b1
    k = 0
    while k + 4 <= n:
        r0, r1, r2, r3 = w1[rows[k]], w1[rows[k + 1]], w1[rows[k + 2]], w1[rows[k + 3]]
        for j in range(hidden):
            a[j] += r0[j] + r1[j] + r2[j] + r3[j]
        k += 4
    while k < n:
        row = w1[rows[k]]
        for j in range(hidden):
            a[j] += row[j]
        k += 1
    for j in range(hidden):
        a[j] = min(max(a[j], np.float32(0)), np.float32(1))
    extra = np.float32(0)
    first = 16 * expert_of(n, king, len(b2) // 16)
    for k in range(first, first + 16):
        row, total = w2[k], b2[k]
        for j in range(hidden):
            total += a[j] * row[j]
        extra += max(total, np.float32(0)) * w3[k]
    return score + int(round(100 * extra))


@nb.njit
def outlook(score, draw):
    """What the network says, but never exactly the value of a draw, so that the score of a search tells one."""
    return score + (draw != 0 and score == draw)


# No cache=True here: cached recursive numba functions crash when reloaded.
@nb.njit
def _negamax(table, board, depth, alpha, beta, ply, outs, acts, path, npath, tt_key, tt_val, history, info, weights, net, draw=0):
    """
    info: [nodes, node limit, stopped, best root action]. tt_val rows: [score, depth, bound, action].
    draw: what a draw is worth to the side to move; to the other side the opposite. What is remembered counts only for the same value.
    """
    info[0] += 1
    if info[0] >= info[1]:
        info[2] = 1
        return 0
    pieces, mine = 0, 0
    for i in range(32):
        pieces += board[i] != 0
        mine += board[i] > 0
    if mine == 0:
        return -WIN + ply
    if ply > 0 and pieces <= tb.MAX_PIECES:
        v = int(table[tb.index_of(board, False)])
        if v == 0:
            return draw
        if v != tb.INVALID:
            return WIN - ply - v if v > 0 else -WIN + ply + (-v - 1)

    key = hash_board(board)
    if ply > 0:
        for i in range(npath + ply - 2, -1, -2):
            if path[i] == key:
                return draw
    path[npath + ply] = key

    out, act = outs[ply], acts[ply]
    n = tb.generate(board, out, act)
    if n == 0:
        return -WIN + ply
    left = 0
    for i in range(32):
        left += out[0, i] != 0
    if (depth <= 0 and left == pieces) or ply >= MAX_PLY - 1:
        return outlook(evaluate(board, weights, net), draw)
    depth = max(depth, 0)

    key ^= draw * 0x2545F4914F6CDD1D
    slot = key & (len(tt_key) - 1)
    tt_move = -1
    if tt_key[slot] == key:
        tt_move = tt_val[slot, 3]
        if ply > 0 and tt_val[slot, 1] >= depth:
            s = int(tt_val[slot, 0])
            s = s - ply if s > DECIDED else s + ply if s < -DECIDED else s
            bound = tt_val[slot, 2]
            if bound == 0 or (bound == 1 and s >= beta) or (bound == 2 and s <= alpha):
                return s

    order = np.empty(n, np.int64)
    for i in range(n):
        order[i] = 1 << 60 if act[i] == tt_move else history[act[i]]
    best, best_act, start_alpha = -WIN * 2, act[0], alpha
    child = np.empty(32, np.int8)
    quiet = left == pieces
    for k in range(n):
        i = int(np.argmax(order))
        order[i] = -1
        for j in range(32):
            child[j] = -out[i, 31 - j]
        new_depth = depth - (n > 1)  # a forced single reply costs no depth
        # Later quiet moves are first searched less deeply, and every later move with a null window;
        # one that turns out better than expected is searched again in full.
        cut = 0
        if quiet and depth >= 3 and k >= REDUCE_AFTER:
            cut = 1 + (k >= 6) + (depth >= 7)
            # a man about to promote is never reduced; sparing sacrifices too was tried and cost the whole gain
            if (board[act[i] // 32] == 1 and act[i] % 32 < 8):
                cut = 0
        if k == 0:
            s = -_negamax(table, child, new_depth, -beta, -alpha, ply + 1, outs, acts, path, npath,
                          tt_key, tt_val, history, info, weights, net, -draw)
        else:
            s = -_negamax(table, child, max(new_depth - cut, 0), -alpha - 1, -alpha, ply + 1, outs, acts, path, npath,
                          tt_key, tt_val, history, info, weights, net, -draw)
            if cut and s > alpha and not info[2]:
                s = -_negamax(table, child, new_depth, -alpha - 1, -alpha, ply + 1, outs, acts, path, npath,
                              tt_key, tt_val, history, info, weights, net, -draw)
            if alpha < s < beta and not info[2]:
                s = -_negamax(table, child, new_depth, -beta, -alpha, ply + 1, outs, acts, path, npath,
                              tt_key, tt_val, history, info, weights, net, -draw)
        if info[2]:
            return 0
        if s > best:
            best, best_act = s, act[i]
            if ply == 0:
                info[3] = best_act
        alpha = max(alpha, s)
        if alpha >= beta:
            history[best_act] += depth * depth + 1
            break
    stored = best + ply if best > DECIDED else best - ply if best < -DECIDED else best
    tt_key[slot] = key
    tt_val[slot, 0], tt_val[slot, 1], tt_val[slot, 3] = stored, depth, best_act
    tt_val[slot, 2] = 1 if best >= beta else 2 if best <= start_alpha else 0
    return best


@nb.njit(nogil=True)
def _search(table, board, max_depth, max_nodes, previous, outs, acts, tt_key, tt_val, history, weights, net, watched=None, draw=0):
    """watched: the `info` of _negamax, for somebody who wants to stop the search from outside."""
    path = np.zeros(len(previous) + MAX_PLY + 1, np.int64)
    path[:len(previous)] = previous
    info = np.array([0, max_nodes, 0, -1], dtype=np.int64) if watched is None else watched
    action, score, reached = -1, 0, 0
    for depth in range(1, max_depth + 1):
        s = _negamax(table, board, depth, -WIN * 2, WIN * 2, 0, outs, acts, path, len(previous),
                     tt_key, tt_val, history, info, weights, net, draw)
        if info[3] >= 0:
            action = info[3]
        if info[2]:
            break
        score, reached = s, depth
        if abs(s) > DECIDED and depth >= WIN - abs(s):  # decided, and no quicker win or longer defence is left to find
            break
    return action, score, reached, info[0]


@nb.njit(nogil=True)
def _analyse(table, board, max_depth, max_nodes, previous, outs, acts, tt_key, tt_val, history, weights, net, watched=None, draw=0):
    """Exact score for every root move, all searched to the same depth."""
    n = tb.generate(board, outs[0], acts[0])
    moves, children = acts[0, :n].copy(), outs[0, :n].copy()
    npath = len(previous)
    path = np.zeros(npath + MAX_PLY + 1, np.int64)
    path[:npath] = previous
    path[npath] = hash_board(board)
    info = np.array([0, max_nodes, 0, -1], dtype=np.int64) if watched is None else watched
    scores, current, reached = np.zeros(n, np.int64), np.zeros(n, np.int64), 0
    child = np.empty(32, np.int8)
    for depth in range(1, max_depth + 1):
        for i in range(n):
            for j in range(32):
                child[j] = -children[i, 31 - j]
            current[i] = -_negamax(table, child, depth - 1, -WIN * 2, WIN * 2, 1, outs, acts, path, npath,
                                   tt_key, tt_val, history, info, weights, net, -draw)
            if info[2]:
                return moves, scores, reached, info[0]
        scores[:], reached = current, depth
        if np.all(np.abs(scores) > DECIDED) and depth >= WIN - np.min(np.abs(scores)):
            break
    return moves, scores, reached, info[0]


def _timed(search, seconds, max_nodes, draw, *args):
    """Call one of the two above and stop it after this many seconds, by taking its nodes away; None: no limit."""
    info = np.array([0, max_nodes, 0, -1], dtype=np.int64)
    if seconds is None:
        return search(*args, info, draw)

    def stop():
        info[1] = 0
    timer = threading.Timer(seconds, stop)
    timer.daemon = True
    timer.start()
    try:
        return search(*args, info, draw)
    finally:
        timer.cancel()


class AlphaBeta:
    def __init__(self, table=None, weights=None, net=None):
        self.net = load_net() if net is None else net  # pass empty_net() for the table alone
        self.weights = np.load(BEST_WEIGHTS) if weights is None else np.asarray(weights, np.float32)
        self.table = np.asarray(tb.load() if table is None else table)
        self.outs = np.zeros((MAX_PLY, tb.MAX_MOVES, 32), np.int8)
        self.acts = np.zeros((MAX_PLY, tb.MAX_MOVES), np.int64)
        self.reset()

    def reset(self):
        self.tt_key = np.zeros(1 << TT_BITS, np.int64)
        self.tt_val = np.zeros((1 << TT_BITS, 4), np.int64)

    def search(self, board, max_nodes=50000, max_depth=60, previous=(), seconds=None, draw=0):
        """
        Returns (action, score, depth, nodes); score is in hundredths of a man.
        seconds: stop after this time, too. The action may be -1 and the depth 0 if it was very short.
        previous: hash_board of earlier positions in the game, oldest first, for repetitions.
        draw: what a draw is worth to the side to move, less than 0 to avoid it; to the other side it is worth the opposite. The score
              is `draw` exactly if the best line ends in one; other scores hold a part of it, see `outlook`.
        """
        history = np.zeros(1024, np.int64)
        return _timed(_search, seconds, max_nodes, draw, self.table, np.ascontiguousarray(board, dtype=np.int8), max_depth, max_nodes,
                      np.array(previous, dtype=np.int64), self.outs, self.acts,
                      self.tt_key, self.tt_val, history, self.weights, self.net)

    def analyse(self, board, max_nodes=200000, max_depth=60, previous=(), seconds=None, draw=0):
        """
        Score every legal move: returns (actions, scores, depth, nodes).
        If depth is 0 the limit was too small and the scores are meaningless.
        """
        history = np.zeros(1024, np.int64)
        return _timed(_analyse, seconds, max_nodes, draw, self.table, np.ascontiguousarray(board, dtype=np.int8), max_depth, max_nodes,
                      np.array(previous, dtype=np.int64), self.outs, self.acts,
                      self.tt_key, self.tt_val, history, self.weights, self.net)
