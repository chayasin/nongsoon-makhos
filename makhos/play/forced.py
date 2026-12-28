"""
Real sacrifices and gifts. A trick is a gift if it is there only because the opponent has just made a mistake.
It is real if the opponent's last move cost them nothing: they could not have done better, and it came all the same.

    python -m makhos.play.forced --seconds 50 --workers 1      count both among the training games, and save them

Real ones are for strong players. Gifts are for the adaptive Trickster against weaker ones: `mistake` is the winning chance the
opponent's move threw away, so a small one is a trap many people walk into, and a large one a plain blunder.

Also measured, both in half-moves:
    seen   the depth from which every search keeps choosing the sacrifice. The deeper, the harder to see
    back   how long it takes until the material is back, None if it never comes within LONGEST. A เซ่น takes nothing back for a while

`sound` tells whether the trick keeps what we had. Without it, a move of ours that throws the advantage away would look "real", too.
"""
import argparse
import concurrent.futures
import glob
import json
import os
import time

import numba as nb
import numpy as np

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import DECIDED
from makhos.engine.rust import fast_engine
from makhos.paths import DATA, GAMES
from makhos.play import cool
from makhos.play.board import moves
from makhos.play.sacrifice import can_capture, forced_line
from makhos.play.sen import _worth, is_sen
from makhos.play.umbrella import find_rom

CLASSES = ('real', 'deep trap', 'plain gift', 'bluff')
DEEP = 5  # half-moves: a mistake that shallower looks do not see is a deep one
NATURAL = 0.1  # chance of being played from which a mistake looks natural
KINDS = ('rom', 'shot', 'sen')  # ทิ้งร่ม, any other trick that wins the material back at once, เซ่น
MISTAKE = 0.05  # winning chance the opponent's last move may cost them
LOST = 0.25  # below this a trick is only a last try
WINNING = 0.70  # winning chance the trick has to bring
OPEN = 0.93  # above this before the trick, the game was over anyway
NODES = 60000
DEEPEST = 16  # half-moves looked at for `seen`
LONGEST = 30  # and for `back`
SEN_CLOSE = 3  # a เซ่น may be scored this much below the best move, as in Trickster

SEN_BEAUTY = 5.0  # a เซ่น counts as much as a man given to take three


def chance(score):
    return 1 / (1 + np.exp(-np.clip(np.asarray(score, float), -900, 900) / 45))


def worth(spectacle, hidden):
    """
    How beautiful a trick is: the one place that decides it. spectacle: what is given and taken, as in makhos/play/cool.py; hidden: the depth in
    half-moves from which it is seen. How hard it is to spot weighs most: a plain exchange that everybody sees is worth little.
    """
    return hidden + min(spectacle, 12) / 4


def class_of(ours, theirs, hidden, natural):
    """
    ours, theirs: winning chance that our move and their move before it gave away. hidden: depth from which searches reject their move,
    None if it was no mistake. natural: how likely somebody like them plays it.
        real        they made no mistake        plain gift     an obvious mistake, or one that hardly anybody makes
        deep trap   it looked natural, and only a deep look shows it        bluff     our own move loses something against the best answer
    """
    if ours > MISTAKE:
        return 'bluff'
    if theirs <= MISTAKE or hidden is None:
        return 'real'
    return 'deep trap' if hidden >= DEEP and natural >= NATURAL else 'plain gift'


GRAND = 3  # pieces given before our first capture, and pieces taken by it
_outs, _acts = np.zeros((20, tb.MAX_MOVES, 32), np.int8), np.zeros((20, tb.MAX_MOVES), np.int64)


@nb.njit
def _count(board):
    n = 0
    for i in range(32):
        n += board[i] < 0
    return n


@nb.njit
def _grand(theirs, given, offers, ply, left, outs, acts):
    """theirs: the board after an offer of ours, seen by the opponent. True if every capture leads to a big first capture of ours."""
    left[0] -= 1
    n, ours = tb.generate(theirs, outs[ply], acts[ply]), _count(theirs)
    if n == 0 or _count(outs[ply, 0]) == ours or left[0] < 0:
        return False  # they need not capture
    now, child = np.empty(32, np.int8), np.empty(32, np.int8)
    for r in range(n):
        for i in range(32):
            now[i] = -outs[ply, r, 31 - i]
        took = given + ours - _count(outs[ply, r])
        m, before, good = tb.generate(now, outs[ply + 1], acts[ply + 1]), _count(now), False
        for k in range(m):
            won = before - _count(outs[ply + 1, k])
            if won:
                good = good or won >= GRAND and took >= GRAND
            elif offers > 0:
                for i in range(32):
                    child[i] = -outs[ply + 1, k, 31 - i]
                good = _grand(child, took, offers - 1, ply + 2, left, outs, acts)
            if good:
                break
        if not good:
            return False
    return True


def grand(board, out):
    """
    Whether our move from `board` to `out` starts what the project's owner calls สวยจัด (lab note 43): at least GRAND pieces given in a row, whatever
    the opponent takes, and then at least GRAND taken by our first capture. Material only: whether it is sound is for the engine to say.
    """
    if (out < 0).sum() < (board < 0).sum():
        return False  # we have captured already
    return bool(_grand(np.ascontiguousarray(-out[::-1], np.int8), 0, 4, 0, np.array([4000]), _outs, _acts))


def reply_of(before, now):
    """Whether `now` can come from `before` by one move of the side to move there."""
    outs, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    n = tb.generate(np.ascontiguousarray(before), outs, acts)
    return any(np.array_equal(-outs[k][::-1], now) for k in range(n))


def seen_from(engine, board, act, deepest=DEEPEST, nodes=4 * NODES):
    """The least depth from which every search up to `deepest` plays `act`; None if the deepest one does not."""
    first = None
    for depth in range(1, deepest + 1):
        a, _, reached, _ = engine.search(board, max_nodes=nodes, max_depth=depth)
        if reached < depth:
            break
        first = None if a != act else first or depth
    return first


def comes_back(engine, board, out, longest=LONGEST, nodes=NODES // 3):
    """
    Half-moves after our move from `board` to `out` until we have taken as much as we gave and nobody has to capture, with
    searches on both sides; None if that does not happen within `longest`. A new king of ours does not count, but taking theirs does.
    """
    given, taken, now, ours = 0, 0, -out[::-1], False
    for ply in range(1, longest + 1):
        outs, acts = moves(now)
        if len(outs) == 0:
            return None if ours else ply - 1  # they cannot move: we have won
        i = int(np.flatnonzero(acts == engine.search(now, max_nodes=nodes)[0])[0]) if len(outs) > 1 else 0
        lost = _worth(now, -1) - _worth(outs[i], -1)
        given, taken = (given, taken + lost) if ours else (given + lost, taken)
        now, ours = -outs[i][::-1], not ours
        if given and taken >= given and not can_capture(now):
            return ply
    return None


def judge(engine, before, board, k, score, kind, gifts=True):
    """What there is to say about the trick `k` in moves(board), scored `score`, after the opponent's move from `before`; None if it was all over.
    gifts: also those that are not real or not sound."""
    outs, acts = moves(board)
    engine.reset()
    _, had, depth, _ = engine.search(before, max_nodes=NODES)
    had = float(chance(-had))  # ours, before the opponent moved, if they play their best
    if not depth or had > OPEN:
        return None
    mistake = float(chance(score)) - had
    if not gifts and (abs(mistake) > MISTAKE or chance(score) < LOST):
        return None
    engine.reset()
    return dict(real=mistake <= MISTAKE, sound=mistake >= -MISTAKE and float(chance(score)) >= LOST, mistake=round(mistake, 3), board=board.tolist(), before=before.tolist(), act=int(acts[k]), kind=kind,
                rom=kind == 'rom', sen=kind == 'sen', score=int(score), had=round(had, 3), seen=seen_from(engine, board, acts[k]),
                back=comes_back(engine, board, outs[k]), proven=int(score > DECIDED))


def find(engine, before, board, gifts=True):
    """The best trick on the board as judge() tells it, with its beauty; None if there is none. before: the position before the opponent's last move."""
    beauty = cool.tricks(engine, board)
    outs, acts = moves(board)
    if len(outs) < 2 or (outs[0] < 0).sum() < (board < 0).sum() or not reply_of(before, board):
        return None
    lines = [forced_line(board, o) for o in outs]
    offers = [k for k, x in enumerate(lines) if x and x.net < 0 and beauty[k] <= 0]  # these may be a เซ่น
    if beauty.max() <= 0 and not offers:
        return None
    engine.reset()
    _, now, depth, _ = engine.analyse(board, max_nodes=NODES)
    k = int(np.argmax(np.where(np.array(now) >= max(now) - 5, beauty, 0)))
    kind = None
    if depth and beauty[k] > 0 and now[k] >= max(now) - 5 and chance(now[k]) >= WINNING:
        kind = 'rom' if k in find_rom(board) else 'shot'
    elif depth and abs(max(now)) <= DECIDED:
        sens = [j for j in offers if beauty[j] <= 0 and now[j] >= max(now) - SEN_CLOSE and is_sen(engine, board, outs[j])]
        if sens:
            k, kind = max(sens, key=lambda j: now[j]), 'sen'
    found = kind and judge(engine, before, board, k, now[k], kind, gifts)
    return found and dict(found, beauty=float(beauty[k]) or SEN_BEAUTY, only=int(sum(np.array(now) >= now[k] - 20) == 1))


def look(job):
    path, seconds, seed = job
    d, rng, engine = np.load(path), np.random.default_rng(seed), fast_engine()
    boards, games, end = d['boards'], d['games'], time.time() + seconds
    out, counts = [], dict(positions=0, tricks=0, **{f'{r}_{k}': 0 for r in ('real', 'gift') for k in KINDS})
    follows = np.flatnonzero(games[1:] == games[:-1]) + 1
    pieces = np.count_nonzero(boards, axis=1)
    follows = follows[pieces[follows] > tb.MAX_PIECES]
    for i in rng.permutation(follows):
        if time.time() > end:
            break
        counts['positions'] += 1
        found = find(engine, boards[i - 1], boards[i])
        if found:
            counts['tricks'] += 1
            counts[f"{'real' if found['real'] else 'gift'}_{found['kind']}"] += 1
            out.append(found)
    return counts, out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, default=50)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(DATA, 'forced.json'))
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(GAMES, '*.npz')), key=os.path.getsize)[-60:]
    seed = int(time.time())
    jobs = [(files[(seed + 7 * i) % len(files)], a.seconds, seed + i) for i in range(a.workers)]
    with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
        parts = list(pool.map(look, jobs))
    total = {k: sum(p[0][k] for p in parts) for k in parts[0][0]}
    found = sorted((x for p in parts for x in p[1]), key=lambda x: (-(x['seen'] or 99), -x['beauty']))
    with open(a.out, 'w') as f:
        json.dump(found, f)
    print(total)
    for name, group in (('real', [x for x in found if x['real']]), ('gifts', [x for x in found if not x['real']])):
        depths = [x['seen'] or 99 for x in group]  # 99: not steadily chosen up to depth 16
        print(name, 'seen from depth:', {d: depths.count(d) for d in sorted(set(depths))})
        for kind in KINDS:
            backs = [x['back'] or 99 for x in group if x['kind'] == kind]  # 99: not within LONGEST
            print('   ', kind, 'material back after:', {d: backs.count(d) for d in sorted(set(backs))})
    print('gifts by mistake under 10%, 20%, 40%, more:', np.histogram([x['mistake'] for x in found if not x['real']], [0, .1, .2, .4, 1.01])[0].tolist())
