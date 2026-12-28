"""
A trick with everything the opponent may answer: every branch, our best answer to it and the score after each of our moves, so that a
page can show them all and none of the lines shown gives anything away.

    tree()     from a position and our first move
    check()    a line that is already written down: where do we give the win away?

Boards are seen by us throughout, scores are ours, in hundredths of a man; above 15000 is a forced win.
"""
import numpy as np

from makhos.engine.alphabeta import DECIDED
from makhos.play import cool
from makhos.play.board import moves
from makhos.play.sacrifice import can_capture
from makhos.play.sen import _worth

NODES = 200_000
LEVEL = 60  # hundredths of a man: less is not clearly better for us
LOSES = 60  # a move of ours that is this much worse than the best gives something away
LONGEST = 16
SAME = 15  # moves of ours this close count as equally good, and the prettier one is shown


def turned(board):
    return np.ascontiguousarray(-np.asarray(board, np.int8)[::-1])


def grade(score):
    """2 won, 1 clearly better, 0 level, -1 and -2 the same for the other side."""
    return int(np.sign(score)) * (2 if abs(score) > DECIDED else 1 if abs(score) >= LEVEL else 0)


def gives_away(best, score):
    return grade(score) < grade(best) and (best - score >= LOSES or grade(best) == 2)


def _look(engine, board, nodes):
    """(boards after the moves, actions, scores), for the side to move."""
    engine.reset()
    outs, acts = moves(board)
    if len(outs) == 1:
        return outs, acts, np.array([engine.search(board, max_nodes=nodes)[1]])
    known, now, _, _ = engine.analyse(board, max_nodes=nodes)
    assert (np.asarray(known) == acts).all()
    return outs, acts, np.asarray(now)


def _square(act, theirs):
    a, b = int(act) // 32, int(act) % 32
    return (32 - a, 32 - b) if theirs else (a + 1, b + 1)  # as people write them, seen by us


def _step(before, out, act, score, theirs):
    after = turned(out) if theirs else out
    old = turned(before) if theirs else before
    a, b = _square(act, theirs)
    taken = [s + 1 for s in range(32) if old[s] != 0 and after[s] == 0 and s + 1 != a]
    return {'by': 'theirs' if theirs else 'ours', 'from': a, 'to': b, 'takes': taken, 'board': after.tolist(), 'score': int(-score if theirs else score)}


def _prettiest(engine, board, outs, now):
    """Our move: the one with the most beauty, or the biggest capture, among those that are as good as the best."""
    fine = [j for j in range(len(outs)) if now[j] >= now.max() - SAME or grade(now[j]) == grade(now.max()) == 2]
    if can_capture(board):
        return max(fine, key=lambda j: ((board < 0).sum() - (outs[j] < 0).sum(), now[j]))
    beauty = cool.tricks(engine, board)
    return max(fine, key=lambda j: (beauty[j], now[j]))


def tree(engine, board, act, nodes=NODES, left=LONGEST):
    """
    {step of ours, 'best': score of the best move instead, 'replies': [{step of theirs, 'free': no capture, 'next': the same again}]}.
    Every reply of theirs if they must capture, else only their best one. It ends where nobody has to capture and we offer nothing more.
    """
    board = np.ascontiguousarray(board, np.int8)
    outs, acts, now = _look(engine, board, nodes)
    k = _prettiest(engine, board, outs, now) if act is None else int(np.argmax(np.where(acts == act, now, -10 ** 6)))
    node = _step(board, outs[k], acts[k], now[k], False)
    node['best'], node['replies'] = int(now.max()), []
    reply = turned(outs[k])
    if left <= 0:
        return node
    outs, acts, now = _look(engine, reply, nodes) if len(moves(reply)[0]) else ((), (), ())
    if not len(outs):
        return node
    free = not can_capture(reply)
    for j in [int(np.argmax(now))] if free else range(len(outs)):
        step = _step(reply, outs[j], acts[j], now[j], True)
        step['free'], step['choices'], step['next'] = free, len(outs), None
        ours = turned(outs[j])
        if not free and len(moves(ours)[0]):
            if can_capture(ours):
                step['next'] = tree(engine, ours, None, nodes, left - 2)
            else:
                after, does, score = _look(engine, ours, nodes)
                best = _prettiest(engine, ours, after, score)
                if can_capture(turned(after[best])) and _worth(after[best], 1) <= _worth(ours, 1):
                    step['next'] = tree(engine, ours, int(does[best]), nodes, left - 2)
        node['replies'].append(step)
    return node


def lines(node, before=()):
    """All ways through the tree, each a list of steps."""
    here = [*before, node]
    if not node['replies']:
        yield here
    for reply in node['replies']:
        if reply['next']:
            yield from lines(reply['next'], [*here, reply])
        else:
            yield [*here, reply]


def look_at(line):
    """What the owner's ratings go by (docs/lab-notes/43): pieces given before our first capture, our biggest capture, and answers without a capture."""
    first, given, biggest, free = None, 0, 0, 0
    for i, step in enumerate(line):
        if step['by'] == 'ours' and step['takes']:
            first = i if first is None else first
            biggest = max(biggest, len(step['takes']))
        elif step['by'] == 'theirs':
            given += len(step['takes']) if first is None else 0
            free += step['free'] and (i < len(line) - 1 or not biggest)
    return dict(given=given, biggest=biggest, free=int(free), steps=len(line))


def says(line):
    """The line as people write it, without a quiet answer at the end: the trick is over there."""
    line = line[:-1] if len(line) > 1 and line[-1].get('free') else line
    return ' '.join(f"{s['from']}{'x' if s['takes'] else '-'}{s['to']}" + (f"({len(s['takes'])})" if len(s['takes']) > 1 else '') for s in line)


def check(engine, board, steps, nodes=NODES):
    """For each step of ours: (number, score of the best move, score of the move shown, the best move) and the score at the end."""
    now, found = np.ascontiguousarray(board, np.int8), []
    for i, step in enumerate(steps):
        after = np.array(step['board'], np.int8)
        if step['by'] == 'ours':
            outs, acts, score = _look(engine, now, nodes)
            k = max((j for j in range(len(outs)) if (outs[j] == after).all()), key=lambda j: score[j])
            best = int(np.argmax(score))
            found.append((i, int(score[best]), int(score[k]), says([_step(now, outs[best], acts[best], score[best], False)])))
        now = after
    engine.reset()
    last = turned(now) if steps[-1]['by'] == 'ours' else now
    end = engine.search(last, max_nodes=nodes)[1] if len(moves(last)[0]) else -20000
    return found, int(-end if steps[-1]['by'] == 'ours' else end)
