"""
Our own opening book, made only by our own search.

    python -m makhos.learn.book grow --net NET --book data/book.sqlite --minutes 60 --workers 2
    python -m makhos.learn.book show --book data/book.sqlite
    python -m makhos.learn.book export --book data/book.sqlite --out data/book.json       for makhos/play/book.py

`grow` can be stopped at any time and goes on where it was. It keeps a graph of positions, always seen by the side to move, so
that a position reached by two move orders, or with the colours exchanged, is one node. Each step takes the position that is
most likely to be reached and still has no moves, searches every move of it, and passes the scores back (minimax).

"Most likely to be reached" is the lowest sum over the moves from the start of
    PLY                              each half-move
    OPPONENT * points given up       the opponent plays all moves, good ones first
    OWN * points given up + SECOND   of our moves only the best, and others within WITHIN points; here a narrow path costs points as well

Facts stay facts: a position that the proof search (engine/src/prove.rs) finds lost, won or held gets that value however
it was scored. A position with a king is never expanded. Without kings every move takes a piece or brings a man forward, so
nothing can be repeated, the 50-move rule cannot count, and the graph has no circles.
"""
import argparse
import heapq
import json
import os
import sqlite3
import threading
import time

import numpy as np

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import BEST_NET, DECIDED

PLY, OPPONENT, OWN = 2, 1, 3
WITHIN, SECOND = 2, 4  # so that the book gets deep instead of wide
WON = 20000  # value of a proven win
EQUAL = 15  # a move this close to the best holds as well as it does
LIKELY = 30  # the opponent may well play a move that gives up this much
NARROW = {1: 6, 2: 2}  # points that a position costs us if only so many moves hold
FADE = 0.7  # the same one move later
CLEAR = 300  # beyond this nobody needs the book
DOUBT = 150  # scores beyond this are worth a proof
LEAST_PIECES = 8
SLACK = 6  # points that a book move may be worse than the best, for variety

# What to grow: name, who we are (0 moves first), moves already played, share of the steps. Squares 0 to 31, seen by the mover
PLANS = (('second after 24-21', 1, ((24, 21),), 0.5), ('second', 1, (), 0.25), ('first', 0, (), 0.25))


def start():
    board = np.zeros(32, np.int8)
    board[:8], board[24:] = -1, 1
    return board


def replies(board):
    """(different boards after each move, seen by the other side; the action of each, -1 where the action does not tell them apart)."""
    outs, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    n = tb.generate(np.ascontiguousarray(board, np.int8), outs, acts)
    found = {}
    for out, act in zip(outs[:n], acts[:n].tolist()):
        found.setdefault(np.ascontiguousarray(-out[::-1]).tobytes(), act)
    actions = list(found.values())
    boards = np.array([np.frombuffer(k, np.int8) for k in found], np.int8).reshape(-1, 32)
    return boards, [a if actions.count(a) == 1 else -1 for a in actions]


def after(moves):
    board = start()
    for a, b in moves:
        boards, actions = replies(board)
        board = boards[actions.index(a * 32 + b)]
    return board


def order(board):
    """Smaller for every position without kings than for all that can come after it."""
    row = np.arange(32) // 4
    return -32 * 8 * int(np.count_nonzero(board)) + int(((7 - row) * (board == 1)).sum() + (row * (board == -1)).sum() + 8 * (np.abs(board) == 2).sum())


class Graph:
    """Lists with one entry for each position. low and high: the result for the side to move is proven to be at least and at most this."""

    def __init__(self):
        self.index, self.boards, self.score, self.low, self.high = {}, [], [], [], []
        self.kids, self.actions, self.order, self.expanded, self.steps = [], [], [], [], []

    def add(self, board, score, low=-1, high=1):
        key = np.asarray(board, np.int8).tobytes()
        if key not in self.index:
            self.index[key] = len(self.boards)
            self.boards.append(np.frombuffer(key, np.int8))
            for x, value in zip((self.score, self.low, self.high, self.kids, self.actions, self.order),
                                (int(score), low, high, None, None, order(board))):
                x.append(value)
        return self.index[key]

    def expand(self, i, judge):
        """Gives node i its moves. judge(board) -> (score, low, high) is asked for new positions only. Returns the new nodes."""
        boards, actions = replies(self.boards[i])
        judged = [None if b.tobytes() in self.index else judge(b) for b in boards]
        return self.attach(i, boards, actions, judged)

    def attach(self, i, boards, actions, judged):
        before = len(self.boards)
        self.kids[i] = [self.add(b, *(j or (0,))) for b, j in zip(boards, judged)]
        self.actions[i] = actions
        self.expanded.append(i)
        return range(before, len(self.boards))

    def solve(self):
        """
        Passes everything back. value[i]: score for the side to move. narrow[0][i]: points that the narrow path ahead costs the side to
        move, narrow[1][i]: the other side.
        """
        n = len(self.boards)
        low, high = list(self.low), list(self.high)
        value = [clamp(s, a, b) for s, a, b in zip(self.score, low, high)]
        narrow = [0.0] * n, [0.0] * n
        self.line = sorted(self.expanded, key=lambda i: self.order[i])
        for i in reversed(self.line):
            kids = self.kids[i]
            if not kids:
                low[i], high[i], value[i] = -1, -1, -WON
                continue
            low[i], high[i] = max(low[i], max(-high[k] for k in kids)), min(high[i], max(-low[k] for k in kids))
            best = max(-value[k] for k in kids)
            value[i] = clamp(best, low[i], high[i])
            if abs(best) < CLEAR:
                hold = sum(-value[k] >= best - EQUAL for k in kids)
                worth = max((-value[k] - narrow[1][k], -k) for k in kids)
                narrow[0][i] = (NARROW.get(hold, 0) if len(kids) > 1 else 0) + FADE * narrow[1][-worth[1]]
                narrow[1][i] = max(narrow[0][k] for k in kids if -value[k] >= best - LIKELY)
        self.value, self.narrow, self.known = value, narrow, (low, high)

    def worth(self, i):
        """For each move of i: how much we like it: its score, less for a narrow path."""
        return [-self.value[k] - self.narrow[1][k] for k in self.kids[i]]

    def costs(self, root, ours):
        """[cost of each position with the opponent to move, with us to move]; how far from being played it is. ours: we move at the root."""
        far = float('inf')
        cost = [far] * len(self.boards), [far] * len(self.boards)
        cost[ours][root] = 0
        for i in self.line:
            for us in (0, 1):
                if cost[us][i] < far and self.kids[i]:
                    likes = self.worth(i) if us else [-self.value[k] for k in self.kids[i]]
                    best = max(likes)
                    chosen = likes.index(best)
                    for n, (k, x) in enumerate(zip(self.kids[i], likes)):
                        if us and best - x > WITHIN:
                            continue
                        more = OWN * (best - x) + SECOND * (n != chosen) if us else OPPONENT * (best - x)
                        cost[1 - us][k] = min(cost[1 - us][k], cost[us][i] + PLY + more)
        return cost

    def open(self, i):
        """May node i be expanded?"""
        b = self.boards[i]
        return (self.kids[i] is None and self.low[i] < 1 and self.high[i] > -1 and abs(self.value[i]) < CLEAR
                and np.count_nonzero(b) >= LEAST_PIECES and np.abs(b).max() < 2)

    def next(self, root, ours, busy=()):
        """The position to expand, or None."""
        cost = self.costs(root, ours)
        queue = [(min(a, b), i) for i, (a, b) in enumerate(zip(*cost)) if self.kids[i] is None and i not in busy and min(a, b) < float('inf')]
        heapq.heapify(queue)
        while queue:
            i = heapq.heappop(queue)[1]
            if self.open(i):
                return i
        return None

    def main_line(self, root, ours):
        """The nodes from root on if both play what the book thinks best."""
        line = [root]
        while self.kids[line[-1]]:
            i = line[-1]
            likes = self.worth(i) if ours else [-self.value[k] for k in self.kids[i]]
            line.append(self.kids[i][int(np.argmax(likes))])
            ours = not ours
        return line

    def choices(self, i, slack=SLACK):
        """[(action, score)] of the moves to play in an expanded position, best first. Only the best may still be unexplored itself."""
        likes = self.worth(i)
        best = max(likes)
        found = [(x, a, -self.value[k]) for x, a, k in zip(likes, self.actions[i], self.kids[i])
                 if a >= 0 and (x == best or x >= best - slack and self.kids[k] is not None and self.known[0][k] < 1)]
        return [(a, v) for x, a, v in sorted(found, key=lambda f: -f[0])]

    def moves_for(self, root, ours, slack=SLACK):
        """{node: choices} for every expanded position that we can reach with the book, whatever the opponent does."""
        found, todo, seen = {}, [(root, bool(ours))], set()
        while todo:
            i, us = todo.pop()
            if (i, us) in seen or not self.kids[i]:
                continue
            seen.add((i, us))
            if us:
                found[i] = self.choices(i, slack)
                todo += [(self.kids[i][self.actions[i].index(a)], False) for a, _ in found[i]]
            else:
                todo += [(k, True) for k in self.kids[i]]
        return found


def clamp(score, low, high):
    if low == 1 or high == -1:
        return WON * low
    return min(max(score, 0 if low == 0 else -WON), 0 if high == 0 else WON)


# ---------------------------------------------------------------- on disk

class File:
    """The graph in one SQLite file: the positions in the order they were found, and the steps. Moves are made again when it is read."""

    def __init__(self, path, **about):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript('''
            create table if not exists about (key text primary key, value text);
            create table if not exists positions (number integer primary key, board blob unique, score int, low int, high int, depth int);
            create table if not exists steps (number integer primary key, position int, plan text, seconds real, searched int, at real);''')
        for key, value in about.items():  # scores of two networks or budgets do not belong in one book
            old = self.db.execute('select value from about where key = ?', (key,)).fetchone()
            if old and old[0] != str(value):
                raise SystemExit(f'this book was made with {key} {old[0]}, not {value}')
            self.db.execute('insert or ignore into about values (?, ?)', (key, str(value)))
        self.db.commit()

    def read(self, most=None):
        """The graph after the first `most` steps, or all."""
        g = Graph()
        rows = {r[0]: r[1:] for r in self.db.execute('select number, board, score, low, high from positions')}
        found = {r[0]: r[1:] for r in rows.values()}
        roots = {after(p[2]).tobytes() for p in PLANS}
        for r in rows.values():
            if r[0] in roots:
                g.add(np.frombuffer(r[0], np.int8), *r[1:])
        steps = self.db.execute('select position, plan, seconds, searched from steps order by number limit ?', (-1 if most is None else most,)).fetchall()
        for position, plan, *spent in steps:
            g.expand(g.index[rows[position][0]], lambda b: found[b.tobytes()])
            g.steps.append((plan, *spent))
        g.solve()
        return g

    def number(self, board):
        return self.db.execute('select number from positions where board = ?', (np.asarray(board, np.int8).tobytes(),)).fetchone()[0]

    def write(self, new, step=None):
        """new: [(board, score, low, high, depth)]; step: (board, plan, seconds, positions searched). All of it or nothing."""
        with self.db:
            self.db.executemany('insert or ignore into positions (board, score, low, high, depth) values (?, ?, ?, ?, ?)',
                                [(np.asarray(b, np.int8).tobytes(), int(s), int(l), int(h), int(d)) for b, s, l, h, d in new])
            if step:
                self.db.execute('insert into steps (position, plan, seconds, searched, at) values (?, ?, ?, ?, ?)', (self.number(step[0]), *step[1:], time.time()))


# ---------------------------------------------------------------- growing

def judge(engine, board, nodes, thousands):
    """(score, low, high, depth) of a position: a search, and a proof where it looks decided."""
    if not len(replies(board)[0]):
        return -WON, -1, -1, 0
    score, depth = engine.search(board, nodes)[1:3]
    low, high = (1, 1) if score > DECIDED else (-1, -1) if score < -DECIDED else (-1, 1)
    if thousands and DOUBT <= abs(score) <= DECIDED:
        said = engine.prove(board, score > 0, thousands)[0]
        if score > 0:
            low, high = (1, 1) if said == 1 else (-1, 0) if said == -1 else (low, high)
        else:
            low, high = (-1, -1) if said == 1 else (0, 1) if said == -1 else (low, high)
    return score, low, high, depth


def grow(file, engines, nodes, thousands, minutes, plans=PLANS, say=print):
    """One thread for each engine. Each step is on disk before the next one starts."""
    g, lock, end = file.read(), threading.Lock(), time.time() + 60 * minutes
    for _, _, moves, _ in plans:
        b = after(moves)
        if b.tobytes() not in g.index:
            engines[0].reset()
            j = judge(engines[0], b, nodes, thousands)
            g.add(b, *j[:3])
            file.write([(b, *j)])
    g.solve()
    roots = {name: (g.index[after(moves).tobytes()], (len(moves) + side) % 2 == 0) for name, side, moves, _ in plans}
    done = {name: sum(s[0] == name for s in g.steps) for name in roots}
    busy, failed = set(), []

    def work(engine):
        try:
            while time.time() < end and not failed:
                with lock:
                    for name, _, _, share in sorted(plans, key=lambda p: done[p[0]] / p[3]):  # the one furthest behind its share
                        i = g.next(*roots[name], busy)
                        if i is not None:
                            break
                    else:
                        return
                    busy.add(i)
                    done[name] += 1
                    boards, actions = replies(g.boards[i])
                    known = [b.tobytes() in g.index for b in boards]
                began = time.time()
                engine.reset()
                judged = [None if k else judge(engine, b, nodes, thousands) for b, k in zip(boards, known)]
                spent, searched = time.time() - began, nodes * (len(known) - sum(known))
                with lock:
                    file.write([(b, *j) for b, j in zip(boards, judged) if j], (g.boards[i], name, spent, searched))
                    g.attach(i, boards, actions, [j and j[:3] for j in judged])
                    g.steps.append((name, spent, searched))
                    busy.remove(i)
                    g.solve()
                    if len(g.steps) % 50 == 0:
                        say(report(g, plans))
        except Exception as e:
            failed.append(e)

    threads = [threading.Thread(target=work, args=(e,)) for e in engines]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        raise failed[0]
    return g


def name(action):
    return '?' if action < 0 else f'{action // 32}-{action % 32}'


def report(g, plans=PLANS):
    lines = [f'{time.strftime("%H:%M")} {len(g.expanded):,} steps, {len(g.boards):,} positions, {sum(s[1] for s in g.steps) / 3600:.2f} hours of one thread, {sum(s[2] for s in g.steps) / 1e9:.2f} billion searched, '
             f'{sum(a == b for a, b in zip(*g.known)):,} decided']
    for what, side, moves, _ in plans:
        root, ours = g.index[after(moves).tobytes()], (len(moves) + side) % 2 == 0
        line = g.main_line(root, ours)
        text = ' '.join(name(g.actions[i][g.kids[i].index(k)]) for i, k in zip(line, line[1:]))
        value = g.value[root] if ours else -g.value[root]
        lines.append(f'  {what}: {value:+d} for us (search alone {g.score[root] if ours else -g.score[root]:+d}), narrow {g.narrow[1 - ours][root]:.1f}, line of {len(line) - 1}: {text}')
    return '\n'.join(lines)


def export(g, path, about, plans=PLANS, slack=SLACK):
    moves = {}
    for _, side, played, _ in plans:
        moves.update(g.moves_for(g.index[after(played).tobytes()], (len(played) + side) % 2 == 0, slack))
    text = {''.join(str(x + 2) for x in g.boards[i].tolist()): [[int(a), int(v)] for a, v in c] for i, c in moves.items() if c}
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump({'about': about, 'moves': text}, f, separators=(',', ':'))
    return len(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['grow', 'show', 'export'])
    ap.add_argument('--book', required=True)
    ap.add_argument('--net', default=BEST_NET)
    ap.add_argument('--nodes', type=int, default=500_000, help='for each position')
    ap.add_argument('--thousands', type=int, default=500, help='for a proof, where a score looks decided')
    ap.add_argument('--minutes', type=float, default=60)
    ap.add_argument('--plan', choices=[p[0] for p in PLANS], help='grow: all steps for this one')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--memory', type=int, default=128, help='MB for proofs, each worker')
    ap.add_argument('--out')
    ap.add_argument('--steps', type=int, help='show, export: only the first steps')
    a = ap.parse_args()
    if a.what == 'grow':
        from makhos.engine.rust import RustEngine
        file = File(a.book, net=os.path.basename(a.net), nodes=a.nodes)
        engines = [RustEngine(a.net, memory=a.memory) for _ in range(a.workers)]
        plans = [p for p in PLANS if a.plan in (None, p[0])]
        print(report(grow(file, engines, a.nodes, a.thousands, a.minutes, plans, lambda s: print(s, flush=True)), plans))
        return
    if not os.path.exists(a.book):
        raise SystemExit(f'{a.book} does not exist')
    file = File(a.book)
    g = file.read(a.steps)
    print(report(g))
    if a.what == 'export':
        about = dict(file.db.execute('select key, value from about').fetchall(), steps=len(g.expanded))
        print(export(g, a.out, about), 'positions written')


if __name__ == '__main__':
    main()
