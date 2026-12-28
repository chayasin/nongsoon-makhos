"""
The endgame table made small enough for a browser: the same results from 5 to 18 MB instead of 216 MB.

Three savings, none of which loses a won, drawn or lost position:
    1. A position with a capture is not stored. Captures are forced and lead to fewer pieces, so one step answers it.
    2. Equal pieces lie next to each other (all squares for one set of pieces, then the next set). Neighbours then
       mostly have the same result, which compresses twice as well as the order of the full table.
    3. With 5 pieces only win, draw or loss is kept, plus (if wanted) the distance of the LOST positions:
       the distance of a win is one more than the smallest distance among the lost positions it leads to.

`step` chooses how exact the 5-piece distances are: 0 none, 2 exact (lost positions always take an even number of
plies), 4, 8, 16 rounded down to a multiple. With 2 to 4 pieces every distance is always kept.

File: magic, step, four stream lengths, then the zlib streams (a browser can unpack them without extra code).
Build with: python -m makhos.engine.small_table [step ...]
"""
import os
import struct
import sys
import time
import zlib
from collections import namedtuple

import numba as nb
import numpy as np

from makhos.engine import alphabeta as ab
from makhos.engine import tablebase as tb
from makhos.paths import DATA

MAGIC = b'MAKHOS5S'
WON = 10000         # a 5-piece win without a known distance; below every win that is counted out
HINT = 900          # largest change of WON by the evaluation
PER_PLY = 40        # taken off WON per ply of a rough distance
DRAW_PLIES = 50
LOW = int(tb.OFFSETS[5])                   # 2 to 4 pieces
SETS, KINDS = int(tb.BINOM[32, 5]), 4 ** 5  # sets of squares, sets of pieces
MARK = 64           # bytes of results between two running counts of lost positions
POW3 = np.array([1, 3, 9, 27, 81], np.int64)
LOSSES = np.array([sum(b // 3 ** i % 3 == 0 for i in range(5)) for b in range(256)], np.int64)

# few: every distance with 2 to 4 pieces (int8, as in the full table); wdl: results with 5 pieces, five per byte
# (0 loss, 1 draw, 2 win); dist: one byte per lost entry of wdl; marks: lost entries before every MARK bytes
Small = namedtuple('Small', 'few wdl dist marks step')


def small_path(step):
    return os.path.join(DATA, f'small_table_5_step{step}.bin')


@nb.njit(cache=True)
def has_capture(board):
    for s in range(32):
        p = board[s]
        if p <= 0:
            continue
        for d in range(2 if p == 1 else 4):
            r, c = s // 4 + tb.DR[d], tb._col(s) + tb.DC[d]
            t = tb._sq(r, c)
            while p == 2 and t >= 0 and board[t] == 0:
                r += tb.DR[d]
                c += tb.DC[d]
                t = tb._sq(r, c)
            if t >= 0 and board[t] < 0:
                land = tb._sq(r + tb.DR[d], c + tb.DC[d])
                if land >= 0 and board[land] == 0:
                    return True
    return False


# ---------------------------------------------------------------- build

@nb.njit(cache=True, parallel=True)
def _unasked(lo, hi):
    """True for entries that need no storage: impossible, or decided by a forced capture."""
    out = np.zeros(hi - lo, np.bool_)
    size = (hi - lo + 255) // 256
    for ch in nb.prange(256):
        board = np.zeros(32, np.int8)
        for i in range(lo + ch * size, min(hi, lo + (ch + 1) * size)):
            tb.decode(i, board)
            out[i - lo] = not tb.is_legal_position(board) or has_capture(board)
    return out


@nb.njit(cache=True)
def _repeat_last(x, skip):
    """An entry nobody asks for may hold anything; the value before it compresses best."""
    last = x.dtype.type(0)
    for i in range(len(x)):
        if skip[i]:
            x[i] = last
        else:
            last = x[i]


@nb.njit(cache=True)
def _shorten_lost_gaps(w, skip, longest=32):
    """
    Long runs of unasked entries that repeat a loss become wins, because every lost entry costs a byte of distance.
    Halves the memory for distances; short runs stay, since breaking them up makes the file larger.
    """
    i = 0
    while i < len(w):
        j = i
        while j < len(w) and skip[j]:
            j += 1
        if j - i > longest and w[i] < 0:
            w[i:j] = 1
        i = j + 1


def _by_kind(block, n):
    return np.ascontiguousarray(block.reshape(-1, 4 ** n).T).ravel()


def build(step=0, table=None, path=None, level=9):
    """Write the small file; returns its path."""
    table = tb.load() if table is None else table
    few = []
    for n in (2, 3, 4):
        lo, hi = int(tb.OFFSETS[n]), int(tb.OFFSETS[n + 1])
        x = _by_kind(np.array(table[lo:hi]), n)
        _repeat_last(x, _by_kind(_unasked(lo, hi), n))
        few.append(x)
    x = _by_kind(np.array(table[LOW:int(tb.OFFSETS[6])]), 5)
    skip = _by_kind(_unasked(LOW, int(tb.OFFSETS[6])), 5)
    w = np.sign(x)
    _repeat_last(w, skip)
    streams = [np.concatenate(few), _pack(w)]
    if step:
        _shorten_lost_gaps(w, skip)
        streams[1] = _pack(w)
        lost = w < 0
        d = (-x[lost].astype(np.int16) - 1) // step  # -(k+1) -> k, then rounded down
        d = d.astype(np.uint8)
        _repeat_last(d, skip[lost])
        streams.append(d)
    else:
        streams.append(np.zeros(0, np.uint8))
    packed = [zlib.compress(s.tobytes(), level) for s in streams]
    path = path or small_path(step)
    with open(path + '.tmp', 'wb') as f:
        f.write(MAGIC + struct.pack('<5I', step, *map(len, packed), len(streams[2])))
        for p in packed:
            f.write(p)
    os.replace(path + '.tmp', path)
    return path


def _pack(w):
    w = np.concatenate([w, np.zeros(-len(w) % 5, np.int8)])
    return ((w + 1).astype(np.uint8).reshape(-1, 5) @ POW3.astype(np.uint8)).astype(np.uint8)


# ---------------------------------------------------------------- load and look up

@nb.njit(cache=True)
def _restore(stored):
    """2 to 4 pieces in the order of the full table, with the captures filled in (they lead to fewer pieces)."""
    few = np.empty(LOW, np.int8)
    board = np.zeros(32, np.int8)
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    for n in range(2, 5):
        lo, kinds, sets = tb.OFFSETS[n], 4 ** n, tb.BINOM[32, n]
        for i in range(lo, tb.OFFSETS[n + 1]):
            few[i] = stored[lo + (i - lo) % kinds * sets + (i - lo) // kinds]
            tb.decode(i, board)
            if not tb.is_legal_position(board):
                few[i] = tb.INVALID
            elif has_capture(board):
                few[i] = _after_capture(few, out, tb.generate(board, out, acts))
    return few


@nb.njit(cache=True)
def _after_capture(few, out, n):
    """Exact value, in the notation of the full table, from the positions after each capture."""
    win, loss, draw = 127, 0, False
    for i in range(n):
        v = int(tb.child_value(few, out[i]))
        if v < 0:
            win = min(win, -v)
        elif v == 0:
            draw = True
        else:
            loss = max(loss, v)
    return win if win < 127 else 0 if draw else -(loss + 2)


@nb.njit(cache=True)
def _marks(wdl):
    marks = np.zeros(len(wdl) // MARK + 1, np.uint32)
    total = 0
    for i in range(len(wdl)):
        if i % MARK == 0:
            marks[i // MARK] = total
        total += LOSSES[wdl[i]]
    return marks


def load(path=None, step=0):
    with open(path or small_path(step), 'rb') as f:
        raw = f.read()
    if raw[:8] != MAGIC:
        raise ValueError('not a small endgame table')
    step, a, b, c, _ = struct.unpack('<5I', raw[8:28])
    few, wdl, dist = (np.frombuffer(zlib.decompress(raw[s:e]), kind) for s, e, kind in
                      ((28, 28 + a, np.int8), (28 + a, 28 + a + b, np.uint8), (28 + a + b, 28 + a + b + c, np.uint8)))
    # copies, because compiled code treats read-only arrays as another type
    return Small(_restore(few), wdl.copy(), dist.copy(), _marks(wdl) if step else np.zeros(0, np.uint32), step)


@nb.njit(cache=True)
def _quiet5(small, board, flip):
    """5 pieces and no capture: (-1 / 0 / 1, plies until a loss, rounded down; -1 when not known)."""
    i = tb.index_of(board, flip) - LOW
    i = i % KINDS * SETS + i // KINDS
    byte, digit = i // 5, i % 5
    result = small.wdl[byte] // POW3[digit] % 3 - 1
    if result >= 0 or small.step == 0:
        return result, -1
    start = byte // MARK
    rank = int(small.marks[start])
    for j in range(start * MARK, byte):
        rank += LOSSES[small.wdl[j]]
    rest = small.wdl[byte]
    for j in range(digit):
        rank += rest % 3 == 0
        rest //= 3
    return result, int(small.dist[rank]) * small.step


@nb.njit(cache=True)
def _child5(small, child, turned, out, acts):
    """(result, plies until a loss or -1) for the opponent after my quiet move; turned, out and acts are scratch space."""
    for j in range(32):
        turned[j] = -child[31 - j]
    if has_capture(turned):
        v = int(_after_capture(small.few, out, tb.generate(turned, out, acts)))
        return (1 if v > 0 else -1 if v < 0 else 0), (-v - 1 if v < 0 else -1)
    return _quiet5(small, turned, False)


@nb.njit(cache=True)
def result(small, board):
    """1, 0 or -1 for the side to move, for a legal position with 2 to 5 pieces."""
    if np.count_nonzero(board) < 5:
        v = small.few[tb.index_of(board, False)]
        return 1 if v > 0 else -1 if v < 0 else 0
    if has_capture(board):
        out, acts = np.empty((tb.MAX_MOVES, 32), np.int8), np.empty(tb.MAX_MOVES, np.int64)
        v = _after_capture(small.few, out, tb.generate(board, out, acts))
        return 1 if v > 0 else -1 if v < 0 else 0
    return _quiet5(small, board, False)[0]


@nb.njit(cache=True)
def _value(small, board, out, acts, out2, acts2, turned):
    if np.count_nonzero(board) < 5:
        return int(small.few[tb.index_of(board, False)])
    n = tb.generate(board, out, acts)
    if has_capture(board):
        return int(_after_capture(small.few, out, n))
    r, plies = _quiet5(small, board, False)
    if r <= 0:
        return 0 if r == 0 else -(plies + 1)
    best = 126
    for i in range(n):
        r, plies = _child5(small, out[i], turned, out2, acts2)
        if r < 0:
            best = min(best, plies + 1)
    return best


@nb.njit(cache=True)
def value(small, board):
    """The number in the full table: exact with step 2, too small by less than `step` otherwise. Needs step > 0."""
    out, out2 = np.empty((tb.MAX_MOVES, 32), np.int8), np.empty((tb.MAX_MOVES, 32), np.int8)
    acts, acts2 = np.empty(tb.MAX_MOVES, np.int64), np.empty(tb.MAX_MOVES, np.int64)
    return _value(small, board, out, acts, out2, acts2, np.empty(32, np.int8))


@nb.njit(cache=True, parallel=True)
def count_errors(small, table, lo, hi, distances):
    """Compares every legal entry in lo..hi: (entries, wrong results, wrong distances)."""
    seen, wrong, off = 0, 0, 0
    size = (hi - lo + 255) // 256
    for ch in nb.prange(256):
        board, turned = np.zeros(32, np.int8), np.zeros(32, np.int8)
        out, out2 = np.empty((tb.MAX_MOVES, 32), np.int8), np.empty((tb.MAX_MOVES, 32), np.int8)
        acts, acts2 = np.empty(tb.MAX_MOVES, np.int64), np.empty(tb.MAX_MOVES, np.int64)
        for i in range(lo + ch * size, min(hi, lo + (ch + 1) * size)):
            if table[i] == tb.INVALID:
                continue
            tb.decode(i, board)
            v = int(table[i])
            seen += 1
            wrong += result(small, board) != (1 if v > 0 else -1 if v < 0 else 0)
            if distances:
                off += _value(small, board, out, acts, out2, acts2, turned) != v
    return seen, wrong, off


# ---------------------------------------------------------------- search

# The search of alphabeta.py with another endgame part. No cache=True: cached recursive functions crash when reloaded.
@nb.njit
def _negamax(small, board, depth, alpha, beta, ply, outs, acts, path, npath, clock, tt_key, tt_val, history, info,
             weights, net):
    """info: [nodes, node limit, stopped, best root action, 1 if the root has at most 5 pieces]. clock: plies without
    a capture or a man's move, per ply."""
    info[0] += 1
    if info[0] >= info[1]:
        info[2] = 1
        return 0
    pieces, mine = 0, 0
    for i in range(32):
        pieces += board[i] != 0
        mine += board[i] > 0
    if mine == 0:
        return -ab.WIN + ply
    if ply > 0 and pieces < 5:
        v = int(small.few[tb.index_of(board, False)])
        if v == 0:
            return 0
        if v != tb.INVALID:
            return ab.WIN - ply - v if v > 0 else -ab.WIN + ply + (-v - 1)
    if ply > 0 and clock[ply] >= DRAW_PLIES:
        return 0

    key = ab.hash_board(board)
    if ply > 0:
        for i in range(npath + ply - 2, -1, -2):
            if path[i] == key:
                return 0
    path[npath + ply] = key

    out, act = outs[ply], acts[ply]
    n = tb.generate(board, out, act)
    if n == 0:
        return -ab.WIN + ply
    left = 0
    for i in range(32):
        left += out[0, i] != 0
    quiet = left == pieces
    known = 2  # result with 5 pieces; 2: more pieces, nothing known
    if pieces == 5:
        if quiet:
            known, plies = _quiet5(small, board, False)
        else:
            v = int(_after_capture(small.few, out, n))
            known = 1 if v > 0 else -1 if v < 0 else 0
            if ply > 0:
                return 0 if v == 0 else ab.WIN - ply - v if v > 0 else -ab.WIN + ply + (-v - 1)
        if ply > 0 and known == 0:
            return 0
        if ply > 0 and (depth <= 0 or info[4] == 0 or small.step == 2 or ply >= ab.MAX_PLY - 2):
            if known > 0 and small.step > 0:
                turned = np.empty(32, np.int8)
                plies = 126
                for i in range(n):
                    r, p = _child5(small, out[i], turned, outs[ply + 1], acts[ply + 1])
                    if r < 0:
                        plies = min(plies, p + 1)
            if small.step == 2:
                return known * (ab.WIN - ply - plies)
            # a rough distance decides between groups, the evaluation inside a group
            hint = ab.evaluate(board, weights, net)
            if small.step == 0:
                return known * WON + min(max(hint, -HINT), HINT)
            most = PER_PLY * small.step // 2
            return known * (WON - PER_PLY * plies) + min(max(hint, -most), most)
    if (depth <= 0 and quiet) or ply >= ab.MAX_PLY - 2:
        return ab.evaluate(board, weights, net)
    depth = max(depth, 0)

    slot = key & (len(tt_key) - 1)
    tt_move = -1
    if tt_key[slot] == key:
        tt_move = tt_val[slot, 3]
        if ply > 0 and tt_val[slot, 1] >= depth:
            s = int(tt_val[slot, 0])
            s = s - ply if s > ab.DECIDED else s + ply if s < -ab.DECIDED else s
            bound = tt_val[slot, 2]
            if bound == 0 or (bound == 1 and s >= beta) or (bound == 2 and s <= alpha):
                return s

    order = np.empty(n, np.int64)
    child = np.empty(32, np.int8)
    count = n
    for i in range(n):
        order[i] = 1 << 60 if act[i] == tt_move else history[act[i]]
        if pieces == 5 and known >= 0:  # never give away a win or a draw
            if quiet:
                r = _child5(small, out[i], child, outs[ply + 1], acts[ply + 1])[0]
            else:
                v = tb.child_value(small.few, out[i])
                r = 1 if v > 0 else -1 if v < 0 else 0
            if r > -known:
                order[i] = -1
                count -= 1
    best, best_act, start_alpha = -ab.WIN * 2, act[0], alpha
    for k in range(count):
        i = int(np.argmax(order))
        order[i] = -1
        for j in range(32):
            child[j] = -out[i, 31 - j]
        new_depth = depth - (n > 1)
        clock[ply + 1] = clock[ply] + 1 if quiet and board[act[i] // 32] == 2 else 0
        cut = 0
        if quiet and depth >= 3 and k >= ab.REDUCE_AFTER:
            cut = 1 + (k >= 6) + (depth >= 7)
            if (board[act[i] // 32] == 1 and act[i] % 32 < 8):
                cut = 0
        if k == 0:
            s = -_negamax(small, child, new_depth, -beta, -alpha, ply + 1, outs, acts, path, npath, clock,
                          tt_key, tt_val, history, info, weights, net)
        else:
            s = -_negamax(small, child, max(new_depth - cut, 0), -alpha - 1, -alpha, ply + 1, outs, acts, path, npath,
                          clock, tt_key, tt_val, history, info, weights, net)
            if cut and s > alpha and not info[2]:
                s = -_negamax(small, child, new_depth, -alpha - 1, -alpha, ply + 1, outs, acts, path, npath, clock,
                              tt_key, tt_val, history, info, weights, net)
            if alpha < s < beta and not info[2]:
                s = -_negamax(small, child, new_depth, -beta, -alpha, ply + 1, outs, acts, path, npath, clock,
                              tt_key, tt_val, history, info, weights, net)
        if info[2]:
            if ply == 0 and info[3] < 0:
                info[3] = act[i]  # stopped before anything was finished: at least a move that keeps the result
            return 0
        if s > best:
            best, best_act = s, act[i]
            if ply == 0:
                info[3] = best_act
        alpha = max(alpha, s)
        if alpha >= beta:
            history[best_act] += depth * depth + 1
            break
    stored = best + ply if best > ab.DECIDED else best - ply if best < -ab.DECIDED else best
    tt_key[slot] = key
    tt_val[slot, 0], tt_val[slot, 1], tt_val[slot, 3] = stored, depth, best_act
    tt_val[slot, 2] = 1 if best >= beta else 2 if best <= start_alpha else 0
    return best


@nb.njit
def _search(small, board, max_depth, max_nodes, previous, quiet_plies, outs, acts, tt_key, tt_val, history, weights, net):
    path = np.zeros(len(previous) + ab.MAX_PLY + 1, np.int64)
    path[:len(previous)] = previous
    clock = np.zeros(ab.MAX_PLY + 1, np.int64)
    clock[0] = quiet_plies
    info = np.array([0, max_nodes, 0, -1, np.count_nonzero(board) <= 5], dtype=np.int64)
    action, score, reached = -1, 0, 0
    for depth in range(1, max_depth + 1):
        s = _negamax(small, board, depth, -ab.WIN * 2, ab.WIN * 2, 0, outs, acts, path, len(previous), clock,
                     tt_key, tt_val, history, info, weights, net)
        if info[3] >= 0:
            action = info[3]
        if info[2]:
            break
        score, reached = s, depth
        if abs(s) > ab.DECIDED and depth >= ab.WIN - abs(s):
            break
    return action, score, reached, info[0]


class SmallTableEngine(ab.AlphaBeta):
    """AlphaBeta with the small table. quiet_plies: plies played since the last capture or man's move."""

    def __init__(self, small=None, weights=None, net=None):
        self.small = load() if small is None else small
        super().__init__(np.zeros(1, np.int8), weights, net)

    def search(self, board, max_nodes=50000, max_depth=60, previous=(), quiet_plies=0):
        return _search(self.small, np.ascontiguousarray(board, dtype=np.int8), max_depth, max_nodes,
                       np.array(previous, dtype=np.int64), quiet_plies, self.outs, self.acts,
                       self.tt_key, self.tt_val, np.zeros(1024, np.int64), self.weights, self.net)

    def analyse(self, *args, **kwargs):
        raise NotImplementedError('only search() works with the small table so far')


if __name__ == '__main__':
    nb.set_num_threads(min(2, nb.config.NUMBA_NUM_THREADS))
    for s in [int(a) for a in sys.argv[1:]] or [0]:
        t = time.time()
        p = build(s)
        print(f'step {s}: {os.path.getsize(p):,} bytes, {time.time() - t:.0f} s, {p}', flush=True)
