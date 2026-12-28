"""
What a quiet เซ่น is for. The owner calls one beautiful only if its point can be seen within a few moves (docs/lab-notes/43), so it is
played on with the engine on both sides until one of these happens:

    won back    we have taken more than we gave
    king        we have a new king, and it is not taken at once
    way free    one of our men can no longer be stopped on its way to becoming a king
    block       the opponent has at most TIGHT moves that lose nothing
"""
import numpy as np

from makhos.play.board import moves
from makhos.play.sacrifice import can_capture, forced_line
from makhos.play.sen import _worth
from makhos.play.trick_tree import _step, turned

SOON = 12  # half-moves
NODES = 20000
TIGHT = 1


def _free_man(board):
    """Whether a man of ours has nobody of theirs in front of it who could stop it."""
    for s in np.flatnonzero(board == 1):
        row, col = s // 4, (s % 4) * 2 + (s // 4 % 2 == 0)
        ahead = [t for t in np.flatnonzero(board < 0) if t // 4 < row and abs((t % 4) * 2 + (t // 4 % 2 == 0) - col) <= row - t // 4 + 1]
        if row <= 3 and not ahead and not (board == -2).any():
            return True
    return False


def _good_moves(board):
    """Moves of the side to move that lose no material at once."""
    lines = [forced_line(board, out) for out in moves(board)[0]]
    return sum(x is None or x.net >= 0 for x in lines)


def point_of(engine, board, out, soon=SOON, nodes=NODES):
    """(point or None, half-moves until it shows, the line as steps) after our move from `board` to `out`."""
    now, ours, given, taken = turned(out), False, 0, 0
    kings, had_free, tight = int((board == 2).sum()), _free_man(board), _good_moves(turned(board)) <= TIGHT
    line = [_step(board, out, int(np.flatnonzero((board > 0) & (out == 0))[0]) * 32 + int(np.flatnonzero((board == 0) & (out > 0))[0]), 0, False)]
    for ply in range(1, soon + 1):
        outs, acts = moves(now)
        if len(outs) == 0:
            return ('block' if not ours else None), ply, line
        engine.reset()
        act, score, _, _ = engine.search(now, max_nodes=nodes)
        i = int(np.flatnonzero(acts == act)[0])
        line.append(_step(now, outs[i], acts[i], score, not ours))
        lost = _worth(now, -1) - _worth(outs[i], -1)
        given, taken = (given, taken + lost) if ours else (given + lost, taken)
        now, ours = turned(outs[i]), not ours
        if can_capture(now):
            continue
        view = now if ours else turned(now)
        if taken > given:
            return 'won back', ply, line
        if (view == 2).sum() > kings:
            return 'king', ply, line
        if _free_man(view) and not had_free:
            return 'way free', ply, line
        if not ours and not tight and _good_moves(now) <= TIGHT:
            return 'block', ply, line
    return None, None, line
