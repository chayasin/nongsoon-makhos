"""
Looks for real tricks in millions of positions: the graphics card proposes (makhos/play/card_tricks.py), the engine decides (makhos/play/forced.py).

    python -m makhos.learn.card_search data/nnue --out out/tricks --minutes 60

Three steps, each on what the one before it left:
    card      moves that may be a trick, by a shallow search of all moves with the network
    glance    the engine with few positions: is the trick still near the best move, was the opponent's last move no mistake, and if it may be a
              เซ่น, does the material really stay away?
    find      forced.find(), the definition itself: ทิ้งร่ม, shot or เซ่น, real or a gift, sound or not

Uses one processor thread and at most GIGABYTES of the card. Writes one line of JSON for each find; run again, it goes on where it stopped.
"""
import argparse
import glob
import json
import os
import time
from collections import Counter

import numpy as np
import torch

from makhos.engine import tablebase as tb
from makhos.engine.rust import fast_engine
from makhos.play import card, card_tricks, cool, forced
from makhos.play.board import moves
from makhos.play.sacrifice import forced_line
from makhos.play.sen import is_sen

GIGABYTES = 3
AT_ONCE = 60000  # positions given to the card in one go
GLANCE = 2000  # positions of the short look
NEAR = 8  # the trick may be this much worse than the best move there
MOVED = 0.15  # and the opponent's last move may have cost this much winning chance


def glance(engine, before, board, acts, beauty, nodes=GLANCE, near=NEAR, moved=MOVED):
    """Whether one of the moves `acts` still looks like a real trick after a short search. beauty: 0 for those that may be a เซ่น."""
    engine.reset()
    known, now, depth, _ = engine.analyse(board, max_nodes=nodes)
    score = dict(zip(np.asarray(known).tolist(), now))
    close = [(a, b) for a, b in zip(acts, beauty) if score.get(a, -30000) >= max(now) - near]
    if not depth or not close:
        return False
    had = float(forced.chance(-engine.search(before, max_nodes=nodes)[1]))
    if had > forced.OPEN + 0.03 or all(abs(float(forced.chance(score[a])) - had) > moved for a, _ in close):
        return False
    if any(b > 0 for _, b in close):
        return True
    outs, all_ = moves(board)
    return any(is_sen(engine, board, outs[k]) for k in range(len(all_)) if all_[k] in {a for a, _ in close})


def by_processor(engine, boards, rows):
    """What card_tricks.propose() returns, but every trick and offer there is, worked out on the processor. To compare."""
    found = []
    for i in rows:
        board = boards[i]
        if np.count_nonzero(board) <= tb.MAX_PIECES:
            continue
        beauty = cool.tricks(engine, board)
        outs, acts = moves(board)
        if len(outs) < 2 or (outs[0] < 0).sum() < (board < 0).sum():
            continue
        lines = [forced_line(board, o) for o in outs]
        found += [(i, acts[k], beauty[k]) for k, x in enumerate(lines) if beauty[k] > 0 or x and x.net < 0]
    return (np.array(x) for x in zip(*found))


def positions(path):
    """(boards, rows whose position before is in the same game)"""
    with np.load(path) as d:
        boards, games = d['boards'], d['games']
    return boards, np.flatnonzero(games[1:] == games[:-1]) + 1


def search(engine, net, boards, rows, counts, known, end=float('inf'), gifts=False, **kinds):
    """Finds among boards[rows], as forced.find tells them, with the row. known: positions already looked at, by their bytes.
    net None: without the card. gifts: also tricks that a mistake made possible, or that are not sound."""
    begin = time.time()
    if net is None:
        row, act, beauty = by_processor(engine, boards, rows)
    else:
        row, src, to, beauty, _ = card_tricks.propose(card.load(boards[rows]), net, **kinds)
        row, act, beauty = rows[row.cpu().numpy()], (src * 32 + to).cpu().numpy(), beauty.cpu().numpy()
    counts['card'] += time.time() - begin
    counts['positions'] += len(rows)
    order = np.argsort(row, kind='stable')
    row, act, beauty = row[order], act[order], beauty[order]
    for part in np.split(np.arange(len(row)), np.flatnonzero(np.diff(row)) + 1) if len(row) else []:
        if time.time() > end:
            return
        i, begin = int(row[part[0]]), time.time()
        before, board = boards[i - 1], boards[i]
        if board.tobytes() in known:
            continue
        known.add(board.tobytes())
        counts['proposed'] += 1
        good = glance(engine, before, board, act[part].tolist(), beauty[part].tolist())
        counts['glance'] += time.time() - begin
        if not good:
            continue
        counts['asked'] += 1
        begin = time.time()
        found = forced.find(engine, before, board, gifts)
        counts['find'] += time.time() - begin
        if found:
            counts[f"{'gift' if not found['real'] else 'real' if found['sound'] else 'unsound'} {found['kind']}"] += 1
            yield i, found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder')
    ap.add_argument('--out', required=True, help='name of the two files, without an ending')
    ap.add_argument('--minutes', type=float, default=60)
    ap.add_argument('--no-sen', action='store_true', help='only ทิ้งร่ม and shots: several times as many positions')
    ap.add_argument('--gifts', action='store_true', help='also tricks that are there only because of a mistake; they are marked')
    ap.add_argument('--skip', type=int, default=0, help='files to leave out at the start')
    a = ap.parse_args()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1, GIGABYTES * 2 ** 30 / total))
    engine, counts, known = fast_engine(), Counter(), set()
    net = card.Net(engine.weights, engine.net)
    state = json.load(open(a.out + '.state.json')) if os.path.exists(a.out + '.state.json') else dict(file=a.skip, row=0, counts={})
    counts.update(state['counts'])
    files, start = sorted(glob.glob(os.path.join(a.folder, '*.npz'))), time.time()
    end = start + 60 * a.minutes
    with open(a.out + '.jsonl', 'a') as out:
        for number in range(state['file'], len(files)):
            boards, rows = positions(files[number])
            for at in range(state['row'], len(rows), AT_ONCE):
                for i, found in search(engine, net, boards, rows[at:at + AT_ONCE], counts, known, gifts=a.gifts, sen=not a.no_sen):
                    out.write(json.dumps(dict(found, file=os.path.basename(files[number]), row=i)) + '\n')
                out.flush()
                with open(a.out + '.state.json', 'w') as f:
                    json.dump(dict(file=number, row=at + AT_ONCE, counts=counts), f)
                print({k: round(v) for k, v in counts.items()}, flush=True)
                if time.time() > end:
                    return
            state['row'] = 0


if __name__ == '__main__':
    main()
