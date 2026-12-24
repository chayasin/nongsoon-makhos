"""
Chains of sacrifices: every offer has to be taken, until the win is proven (docs/tasks/14-sacrifice-chains.md).

    python -m play.chains forward --seconds 60      look for them in self-play and live games
    python -m play.chains backward --seconds 60     compose them by undoing captures
"""
import argparse
import concurrent.futures
import glob
import json
import os
import time
from dataclasses import dataclass

import numba as nb
import numpy as np

from engine import tablebase as tb

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MAX_OFFERS = 7
LIMIT = 200000  # positions per solve


# No cache=True: cached recursive numba functions crash when reloaded.
@nb.njit
def _solve(table, board, mine, offers, given, info):
    """
    Pieces we give at least, on the way to a proven win, against every defence; -1 if there is no such chain.
    board is seen by the side to move. info: [positions left]
    """
    info[0] -= 1
    if info[0] < 0:
        return -1
    pieces = 0
    for i in range(32):
        pieces += board[i] != 0
    out, acts = np.empty((tb.MAX_MOVES, 32), np.int8), np.empty(tb.MAX_MOVES, np.int64)
    n = tb.generate(board, out, acts)
    if n == 0:
        return -1 if mine else given
    left = 0
    for i in range(32):
        left += out[0, i] != 0
    capture = left < pieces
    best = -1
    if pieces <= tb.MAX_PIECES:
        v = table[tb.index_of(board, False)]
        if mine:
            if v <= 0:
                return -1
            best = given
        else:
            if v >= 0:
                return -1
            if not capture:
                return given
    if mine:
        if not capture and offers == 0:
            return best
        for k in range(n):
            child = -out[k][::-1]
            if not capture and not _can_capture(child):
                continue
            r = _solve(table, child, False, offers if capture else offers - 1, given, info)
            if r > best:
                best = r
        return best
    if not capture:
        return -1  # the opponent has a free move and the result is not known
    worst = 99
    for k in range(n):
        lost = pieces
        for i in range(32):
            lost -= out[k, i] != 0
        r = _solve(table, -out[k][::-1], True, offers, given + lost, info)
        if r < 0:
            return -1
        worst = min(worst, r)
    return worst


@nb.njit
def _can_capture(board):
    out, acts = np.empty((tb.MAX_MOVES, 32), np.int8), np.empty(tb.MAX_MOVES, np.int64)
    n = tb.generate(board, out, acts)
    if n == 0:
        return False
    a = b = 0
    for i in range(32):
        a += board[i] != 0
        b += out[0, i] != 0
    return b < a


def solve(table, board, offers=MAX_OFFERS, limit=LIMIT):
    info = np.array([limit])
    r = _solve(table, np.ascontiguousarray(board, np.int8), True, offers, 0, info)
    return -1 if info[0] < 0 else int(r)


@dataclass(frozen=True)
class Chain:
    given: int  # pieces given at least, one offer after another, on the way to a proven win

    @property
    def size(self):
        """For comparing with ทิ้งร่ม and shots: a chain of three beats a capture of three, a long one beats everything."""
        return self.given + 1.5


def find_chains(table, board, least=2, offers=6, limit=LIMIT):
    """{index in moves(board): Chain} for quiet moves that start a forced chain giving `least` pieces or more."""
    outs = np.empty((tb.MAX_MOVES, 32), np.int8)
    n = tb.generate(np.ascontiguousarray(board, np.int8), outs, np.empty(tb.MAX_MOVES, np.int64))
    if n < 2 or np.count_nonzero(outs[0]) < np.count_nonzero(board):
        return {}
    found = {}
    for i in range(n):
        child = -outs[i][::-1]
        if _can_capture(child):
            info = np.array([limit // 4])
            given = int(_solve(table, np.ascontiguousarray(child), False, offers - 1, 0, info))
            if given >= least and info[0] >= 0:
                found[i] = Chain(given)
    return found


def line(table, board, offers=MAX_OFFERS):
    """[(side, board after the move, seen by us)] with our best chain against the defence that gives us least to give."""
    from play.board import moves
    board, mine, given, steps = np.asarray(board, np.int8), True, 0, []
    for _ in range(40):
        outs, _ = moves(board)
        pieces = np.count_nonzero(board)
        if len(outs) == 0:
            break
        capture = np.count_nonzero(outs[0]) < pieces
        options = []
        for out in outs:
            child = -out[::-1]
            if mine and not capture and (offers == 0 or not _can_capture(child)):
                continue
            left = offers - (mine and not capture)
            r = _solve(table, child, not mine, left, given + (0 if mine else pieces - np.count_nonzero(out)), np.array([LIMIT]))
            options.append((r, len(options), out, left))
        options = [o for o in options if o[0] >= 0]
        if not options:
            break
        r, _, out, left = (max if mine else min)(options, key=lambda o: o[:2])
        if mine and pieces <= tb.MAX_PIECES and r <= given:
            break  # nothing more to give: the table wins from here
        if not mine:
            given += pieces - np.count_nonzero(out)
        steps.append((mine, (out if mine else -out[::-1]).copy()))
        board, mine, offers = -out[::-1], not mine, left
    return steps


def picture(board):
    ch = {0: '.', 1: 'o', 2: 'O', -1: 'x', -2: 'X'}
    rows = [['.'] * 8 for _ in range(8)]
    for i, v in enumerate(board):
        rows[i // 4][i % 4 * 2 + (i // 4 % 2 == 0)] = ch[int(v)]
    return [''.join(r) for r in rows]


def undo(board, rng):
    """Boards one offer and one capture earlier, all seen by us with us to move. Only a guess: solve() has to confirm them."""
    def sq(r, c):
        return r * 4 + c // 2 if 0 <= r < 8 and 0 <= c < 8 else -1
    found = []
    for x in np.flatnonzero(board < 0):
        r, c = x // 4, x % 4 * 2 + (x // 4 % 2 == 0)
        came = [(board[x], 1)] + ([(-1, 1)] if board[x] == -2 and r == 7 else [])
        for piece, _ in came:
            for dr, dc in ((1, -1), (1, 1), (-1, -1), (-1, 1)):
                if piece == -1 and dr < 0:
                    continue
                over = sq(r - dr, c - dc)
                if over < 0 or board[over] != 0:
                    continue
                for step in range(2, 8 if piece == -2 else 3):
                    start = sq(r - dr * step, c - dc * step)
                    if start < 0 or board[start] != 0:
                        break
                    if piece == -1 and start >= 28:
                        break
                    for ours in (1, 2):
                        if ours == 1 and over < 4:
                            continue
                        b = board.copy()
                        b[x], b[start], b[over] = 0, piece, ours
                        found.append(b)
    earlier = []
    for b in found:
        for y in np.flatnonzero(b > 0):
            r, c = y // 4, y % 4 * 2 + (y // 4 % 2 == 0)
            for dr, dc in ((1, -1), (1, 1), (-1, -1), (-1, 1)):
                if b[y] == 1 and dr < 0:
                    continue
                for step in range(1, 8 if b[y] == 2 else 2):
                    start = sq(r + dr * step, c + dc * step)
                    if start < 0 or b[start] != 0:
                        break
                    e = b.copy()
                    e[y], e[start] = 0, b[y]
                    earlier.append(e)
        now = [b]
        for _ in range(3):  # or our move was a capture of up to three pieces, which come back
            now = [e for q in now for e in _uncapture(q, sq)]
            rng.shuffle(now)
            now = now[:12]
            earlier.extend(now)
    rng.shuffle(earlier)
    return earlier


def _uncapture(board, sq):
    """Boards before one jump of ours, with the piece it took put back."""
    out = []
    for y in np.flatnonzero(board > 0):
        r, c = y // 4, y % 4 * 2 + (y // 4 % 2 == 0)
        for piece in (1, 2) if board[y] == 2 and r == 0 else (board[y],):
            for dr, dc in ((1, -1), (1, 1), (-1, -1), (-1, 1)):
                over = sq(r + dr, c + dc)
                if (piece == 1 and dr < 0) or over < 0 or board[over] != 0:
                    continue
                for step in range(2, 8 if piece == 2 else 3):
                    start = sq(r + dr * step, c + dc * step)
                    if start < 0 or board[start] != 0:
                        break
                    for theirs in (-1, -1, -2):
                        if theirs == -1 and over >= 28:
                            continue
                        e = board.copy()
                        e[y], e[start], e[over] = 0, piece, theirs
                        out.append(e)
    return out


def edge(b):
    """Our material minus theirs, a king counted as three men."""
    return int((b == 1).sum() - (b == -1).sum() + 3 * ((b == 2).sum() - (b == -2).sum()))


def plausible(b):
    """Could be a real game: at most 8 pieces a side, few kings, no man on its last row."""
    return ((b > 0).sum() <= 8 and (b < 0).sum() <= 8 and (b == 2).sum() <= 1 and (b == -2).sum() <= 1
            and not (b[:4] == 1).any() and not (b[28:] == -1).any())


def forward(job):
    seed, seconds = job
    rng, table, found, seen, end = np.random.default_rng(seed), tb.load(), {}, 0, time.time() + seconds
    files = sorted(glob.glob(os.path.join(ROOT, 'data', 'nnue', '*.npz')))
    boards = np.load(files[seed % len(files)])['boards']
    while time.time() < end:
        b = boards[rng.integers(len(boards))]
        if np.count_nonzero(b) <= 5:
            continue
        seen += 1
        r = solve(table, b, limit=30000)
        if r >= 2 and edge(b) <= 0:
            found[b.tobytes()] = r
    return seen, [(r, np.frombuffer(k, np.int8).tolist()) for k, r in found.items()]


def backward(job):
    seed, seconds = job
    rng, table, end = np.random.default_rng(seed), tb.load(), time.time() + seconds
    best, tried = {}, 0
    while time.time() < end:
        b = np.zeros(32, np.int8)  # a small won position to start from
        b[rng.choice(32, int(rng.integers(2, 6)), replace=False)] = 1
        for i in np.flatnonzero(b):
            b[i] = rng.choice([1, 1, 2, -1, -1, -2])
        if not plausible(b) or not (b > 0).any() or not (b < 0).any() or table[tb.index_of(b, False)] <= 0:
            continue
        beam = [(0, b)]
        while beam and time.time() < end:
            after = {}
            for r, b in beam:
                for e in undo(b, rng)[:60]:
                    if not plausible(e):
                        continue
                    tried += 1
                    q = solve(table, e, limit=60000)
                    if q > r or (q == r and q >= 0 and edge(e) < edge(b)):
                        after[e.tobytes()] = q
            for k, q in after.items():
                e = np.frombuffer(k, np.int8)
                if q >= 3 and edge(e) <= 0 and not _can_capture(e):
                    best[k] = q
            keys = list(after)
            rng.shuffle(keys)
            beam = [(after[k], np.frombuffer(k, np.int8)) 
                    for k in sorted(keys, key=lambda k: -after[k] + max(0, edge(np.frombuffer(k, np.int8))) * 1.5)[:16]]
    top = sorted(best.items(), key=lambda kv: (-kv[1], edge(np.frombuffer(kv[0], np.int8))))[:3000]
    return tried, [(r, np.frombuffer(k, np.int8).tolist()) for k, r in top]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('way', choices=['forward', 'backward'])
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--show', type=int, default=2)
    args = ap.parse_args()
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map({'forward': forward, 'backward': backward}[args.way],
                              [(int(time.time()) + i, args.seconds) for i in range(args.workers)]))
    chains = sorted((c for p in parts for c in p[1]), key=lambda c: (-c[0], edge(np.array(c[1]))))
    print(f"{args.way}: {sum(p[0] for p in parts):,} positions tried, {len(chains):,} chains; pieces given:",
          dict(sorted({int(k): int(v) for k, v in zip(*np.unique([c[0] for c in chains], return_counts=True))}.items())) if chains else '')
    with open(os.path.join(ROOT, 'data', f'chains_{args.way}.json'), 'w') as f:
        json.dump(chains, f)
    table = tb.load()
    for r, b in chains[:args.show]:
        print(f"\ngives {r}, material {edge(np.array(b)):+d}:")
        rows = [picture(b)] + [picture(s) for _, s in line(table, b)]
        for k in range(0, len(rows), 8):
            print('\n'.join('  '.join(p[y] for p in rows[k:k + 8]) for y in range(8)) + '\n')
