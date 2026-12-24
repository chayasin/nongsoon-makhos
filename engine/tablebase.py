"""
Exact endgame tablebase for Makhos (every position with 2..MAX_PIECES pieces).

Positions are stored from the side-to-move's perspective, using the same 32-vector as
MakhosEnv._get_perspective_board(): 1 my man, 2 my king, -1 opponent man, -2 opponent king.

Stored value (int8), distances in plies under perfect play:
    0        draw
    k > 0    side to move wins in k plies
    -(k+1)   side to move loses in k plies (-1 = already lost)
    127      impossible position (man on its promotion row, or a side with no pieces)

The solver ignores the 50-ply and repetition draw rules.
With 5 pieces: 216 MB, about 10 minutes to build with 4 threads, longest win 99 plies.
Compiled code keeps these constants: after changing MAX_PIECES, delete the __pycache__ folders.

Build with: python -m engine.tablebase
"""
import os
import time
from math import comb

import numba as nb
import numpy as np

MAX_PIECES = 5
INVALID = 127
MAX_MOVES = 256
TABLE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', f'tablebase_{MAX_PIECES}.npy'))

BINOM = np.array([[comb(n, k) for k in range(MAX_PIECES + 1)] for n in range(33)], dtype=np.int64)
# OFFSETS[n] is where the n-piece block starts in the flat table
OFFSETS = np.zeros(MAX_PIECES + 2, dtype=np.int64)
for _n in range(2, MAX_PIECES + 1):
    OFFSETS[_n + 1] = OFFSETS[_n] + comb(32, _n) * 4 ** _n

DR = np.array([-1, -1, 1, 1], dtype=np.int64)
DC = np.array([-1, 1, -1, 1], dtype=np.int64)


@nb.njit(cache=True)
def _sq(r, c):
    return r * 4 + c // 2 if 0 <= r < 8 and 0 <= c < 8 else -1


@nb.njit(cache=True)
def _col(s):
    return (s % 4) * 2 + (1 if (s // 4) % 2 == 0 else 0)


@nb.njit(cache=True)
def _jumps(board, src, out, acts, n):
    """
    Append all maximal capture sequences for the piece on src.
    Uses an explicit stack: recursive numba functions crash when loaded from the cache.
    """
    piece = board[src]
    stack = np.empty((64, 32), np.int8)
    squares = np.empty(64, np.int64)
    depths = np.empty(64, np.int64)
    stack[0], squares[0], depths[0] = board, src, 0
    top = 1
    cur = np.empty(32, np.int8)
    while top > 0:
        top -= 1
        cur[:] = stack[top]
        s, depth = squares[top], depths[top]
        r, c = s // 4, _col(s)
        found = False
        if not (piece == 1 and depth > 0 and r == 0):  # promotion ends a man's turn
            for d in range(1 if piece == 1 else 3, -1, -1):  # reversed, so pops follow engine order
                dr, dc = DR[d], DC[d]
                nr, nc = r + dr, c + dc
                t = _sq(nr, nc)
                if piece == 2:
                    while t >= 0 and cur[t] == 0:
                        nr += dr
                        nc += dc
                        t = _sq(nr, nc)
                if t < 0 or cur[t] >= 0:
                    continue
                land = _sq(nr + dr, nc + dc)
                if land < 0 or cur[land] != 0:
                    continue
                found = True
                stack[top] = cur
                stack[top, s], stack[top, t], stack[top, land] = 0, 0, piece
                squares[top], depths[top] = land, depth + 1
                top += 1
        if not found and depth > 0:
            if n >= len(out):
                raise ValueError("move buffer is full")
            out[n] = cur
            if piece == 1 and r == 0:
                out[n, s] = 2
            acts[n] = src * 32 + s
            n += 1
    return n


@nb.njit(cache=True)
def generate(board, out, acts):
    """Fill out[i] (board after my move, still in my perspective) and acts[i]; return the count."""
    n = 0
    for s in range(32):
        if board[s] > 0:
            n = _jumps(board, s, out, acts, n)
    if n:
        return n
    for s in range(32):
        piece = board[s]
        if piece <= 0:
            continue
        for d in range(2 if piece == 1 else 4):
            r, c = s // 4 + DR[d], _col(s) + DC[d]
            t = _sq(r, c)
            while t >= 0 and board[t] == 0:
                out[n] = board
                out[n, s] = 0
                out[n, t] = 2 if (piece == 1 and r == 0) else piece
                acts[n] = s * 32 + t
                n += 1
                if piece == 1:
                    break
                r += DR[d]
                c += DC[d]
                t = _sq(r, c)
    return n


@nb.njit(cache=True)
def index_of(board, flip):
    """Flat index of a board, or of its opponent's view when flip is True."""
    n, rank, code = 0, 0, 0
    for i in range(32):
        p = -board[31 - i] if flip else board[i]
        if p != 0:
            n += 1
            rank += BINOM[i, n]
            code = code * 4 + (p - 1 if p > 0 else 1 - p)
    return OFFSETS[n] + rank * 4 ** n + code


@nb.njit(cache=True)
def decode(idx, board):
    """Inverse of index_of; returns the piece count."""
    n = 2
    while idx >= OFFSETS[n + 1]:
        n += 1
    idx -= OFFSETS[n]
    rank, code = idx // 4 ** n, idx % 4 ** n
    board[:] = 0
    s = 31
    for k in range(n, 0, -1):
        while BINOM[s, k] > rank:
            s -= 1
        rank -= BINOM[s, k]
        digit = code % 4
        code //= 4
        board[s] = digit + 1 if digit < 2 else 1 - digit
        s -= 1
    return n


@nb.njit(cache=True)
def is_legal_position(board):
    mine, theirs = 0, 0
    for i in range(32):
        p = board[i]
        if (p == 1 and i < 4) or (p == -1 and i >= 28):
            return False
        mine += p > 0
        theirs += p < 0
    return mine > 0 and theirs > 0


@nb.njit(cache=True)
def child_value(table, child):
    """Table value of a position after my move, from the opponent's point of view."""
    for i in range(32):
        if child[i] < 0:
            return table[index_of(child, True)]
    return np.int8(-1)  # opponent has nothing left


@nb.njit(cache=True, parallel=True)
def _mark_invalid(table):
    for idx in nb.prange(len(table)):
        board = np.zeros(32, np.int8)
        decode(idx, board)
        if not is_legal_position(board):
            table[idx] = INVALID


@nb.njit(cache=True, parallel=True)
def _solve_pass(table, lo, hi, k):
    """Resolve positions decided in exactly k plies. Odd k are wins, even k are losses."""
    chunks = 512
    size = (hi - lo + chunks - 1) // chunks
    changed = 0
    for ch in nb.prange(chunks):
        board = np.zeros(32, np.int8)
        out = np.zeros((MAX_MOVES, 32), np.int8)
        acts = np.zeros(MAX_MOVES, np.int64)
        for idx in range(lo + ch * size, min(hi, lo + (ch + 1) * size)):
            if table[idx] != 0:
                continue
            decode(idx, board)
            n = generate(board, out, acts)
            if k % 2:
                for i in range(n):
                    v = child_value(table, out[i])
                    if v < 0 and -v <= k:
                        table[idx] = k
                        changed += 1
                        break
            else:
                lost = True
                for i in range(n):
                    v = child_value(table, out[i])
                    if v <= 0 or v > k - 1:
                        lost = False
                        break
                if lost:
                    table[idx] = -(k + 1)
                    changed += 1
    return changed


def build(path=TABLE_PATH, threads=8):
    nb.set_num_threads(min(threads, nb.config.NUMBA_NUM_THREADS))
    table = np.zeros(OFFSETS[MAX_PIECES + 1], dtype=np.int8)
    _mark_invalid(table)
    longest = 0
    for n in range(2, MAX_PIECES + 1):
        lo, hi, start = OFFSETS[n], OFFSETS[n + 1], time.time()
        k, idle = 0, 0
        # smaller tables can feed in results up to `longest` plies deep
        while idle < 2 or k <= longest + 1:
            if k > 125:
                print('stopped: longer wins do not fit in int8 and are stored as draws')  # not reached with 5 pieces
                break
            changed = _solve_pass(table, lo, hi, k)
            idle = 0 if changed else idle + 1
            k += 1
        block = table[lo:hi]
        valid = block[block != INVALID]
        longest = max(longest, int(valid.max()))
        print(f"{n} pieces: {len(valid):,} positions | win {np.mean(valid > 0):.1%} "
              f"draw {np.mean(valid == 0):.1%} loss {np.mean(valid < 0):.1%} | "
              f"longest win {valid.max()} plies | {time.time() - start:.0f}s", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp.npy'
    np.save(tmp, table)
    os.replace(tmp, path)
    return table


def load(path=TABLE_PATH):
    """Memory-mapped table, shared between worker processes."""
    return np.load(path, mmap_mode='r')


def probe(table, board):
    """Exact result for the side to move (1, 0 or -1), or None if the table does not cover it."""
    if not 2 <= np.count_nonzero(board) <= MAX_PIECES or not is_legal_position(board):
        return None
    return int(np.sign(table[index_of(board, False)]))


if __name__ == "__main__":
    build()
