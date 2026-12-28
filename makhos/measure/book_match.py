"""
What is the opening book worth? The same engine with and without it, from the starting position, colours in turn.

    python -m makhos.measure.book_match --book data/book.json --net NET --games 2000 --nodes 40000 --workers 2

Two equal engines would play the same game again and again. So each search gets a random part of the positions, 0.7 to 1.3 times
--nodes, for both sides alike. Games can still be alike; the margin therefore counts games that share the position after 16
half-moves as one group. --out adds the games to a file, and a second call with it goes on.
"""
import argparse
import json
import os
import random
import threading
import time

import numpy as np

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import BEST_NET, DECIDED
from makhos.learn.book import start
from makhos.play.book import Book

GROUP = 16  # half-moves after which equal positions make games one group
TABLE = 2000  # scores beyond this come from the endgame tables


def play(with_book, without, book, first, nodes, rng):
    """One game. first: the side with the book begins. Returns (its result, half-moves of the book, key of the group, half-moves)."""
    for e in (with_book, without):
        e.reset()
    outs, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    board, past, clock, used, group = start(), [], 0, 0, ''
    for ply in range(300):
        ours = (ply % 2 == 0) == first
        sign = 1 if ours else -1
        if ply == GROUP:
            group = board.tobytes().hex()
        if clock >= 50 or sum(np.array_equal(b, board) for b in past[-2::-2]) >= 2:
            return 0, used, group, ply
        n = tb.generate(board, outs, acts)
        if not n:
            return -sign, used, group, ply
        known = book.pick(board, rng) if ours and book else None
        if n == 1:
            i = 0
        elif known:
            i, used = acts[:n].tolist().index(known[0]), used + 1
        else:
            before = Before(past)
            action, score = (with_book if ours else without).search(board, int(nodes * rng.uniform(0.7, 1.3)), previous=before)[:2]
            if abs(score) > TABLE:
                return sign if score > 0 else -sign, used, group, ply
            if np.count_nonzero(board) <= 6 and score == 0:
                return 0, used, group, ply
            i = acts[:n].tolist().index(action)
        clock += 1
        if np.any(((board == 1) | (board < 0)) & (outs[i] == 0)):
            clock = 0
        past.append(board)
        board = np.ascontiguousarray(-outs[i][::-1])
    return 0, used, group, 300


class Before:
    """Earlier boards in the form RustEngine wants."""

    def __init__(self, boards):
        self.boards = np.array(boards, np.int8).reshape(-1, 32)

    def __len__(self):
        return len(self.boards)


def summary(games):
    """(score, 95% margin, groups) of the rows [result, book half-moves, group, half-moves, first]; games of a group are not independent."""
    x = np.array([(g[0] + 1) / 2 for g in games])
    groups = {}
    for g, v in zip(games, x - x.mean()):
        groups.setdefault((g[2] or str(len(groups)), g[4]), []).append(v)
    sums = np.array([sum(v) for v in groups.values()])
    return x.mean(), 1.96 * np.sqrt((sums ** 2).sum()) / len(x), len(groups)


def tell(games):
    lines = []
    for what, part in (('all', games), ('with the book first', [g for g in games if g[4]]), ('with the book second', [g for g in games if not g[4]])):
        if part:
            s, m, n = summary(part)
            r = [g[0] for g in part]
            lines.append(f'{what}: {s:.2%} ± {m:.2%}  ({r.count(1)} won, {r.count(0)} drawn, {r.count(-1)} lost; {n} groups; '
                         f'{np.mean([g[1] for g in part]):.1f} moves from the book, {np.mean([g[3] for g in part]):.0f} half-moves)')
    return '\n'.join(lines)


def main():
    from makhos.engine.rust import RustEngine
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--book', help='without it: both sides play without a book, which must give 50%%')
    ap.add_argument('--net', default=BEST_NET)
    ap.add_argument('--games', type=int, default=2000)
    ap.add_argument('--nodes', type=int, default=40000)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--minutes', type=float, default=1e9)
    ap.add_argument('--out')
    a = ap.parse_args()
    book, lock, end = Book(a.book) if a.book else None, threading.Lock(), time.time() + 60 * a.minutes
    games = [json.loads(line) for line in open(a.out)] if a.out and os.path.exists(a.out) else []
    todo = iter(range(len(games), a.games))
    failed = []

    def work():
        try:
            pair = [RustEngine(a.net, memory=1) for _ in range(2)]
            while time.time() < end:
                with lock:
                    k = next(todo, None)
                if k is None:
                    break
                row = [*play(*pair, book, k % 2 == 0, a.nodes, random.Random(a.seed * 1_000_003 + k)), int(k % 2 == 0)]
                with lock:
                    games.append(row)
                    if a.out:
                        with open(a.out, 'a') as f:
                            f.write(json.dumps(row) + '\n')
                    if len(games) % 200 == 0:
                        print(tell(games).split('\n')[0], flush=True)
        except Exception as e:
            failed.append(e)

    threads = [threading.Thread(target=work) for _ in range(a.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if games:
        print(tell(games))
    if failed:
        raise failed[0]


if __name__ == '__main__':
    main()
