"""
เซ่น: a sacrifice that takes nothing back. The piece is given to open a way, win space or block a path.

Different from a ทิ้งร่ม or a shot (makhos/play/umbrella.py), which win the material back at once. Getting a king
through the opened way does not count as taking back.
"""
import numpy as np

from makhos.play.board import moves
from makhos.play.sacrifice import KING_VALUE, can_capture, forced_line

PLIES = 8  # half-moves played on after the sacrifice
NODES = 3000  # for each of them
SOUND = -20  # lowest score, for the side that gives, at which it is still a เซ่น and not a mistake


def _worth(board, sign):
    side = board * sign
    return int((side == 1).sum() + KING_VALUE * (side == 2).sum())


def is_sen(engine, board, out, sound=SOUND):
    """Whether the move that turns `board` into `out` (both seen by the mover) is a เซ่น. Uses the engine's searches."""
    if (out < 0).sum() < (board < 0).sum() or not can_capture(-out[::-1]):
        return False  # we captured, or nothing is offered
    line = forced_line(board, out)
    if line is None or line.net >= 0:
        return False
    outs, _ = moves(board)
    if all((n := forced_line(board, o)) is not None and n.net < 0 for o in outs):
        return False  # something was lost whatever we played
    score = -engine.search(-out[::-1], max_nodes=2 * NODES)[1]
    if score < sound:
        return False
    given = taken = 0
    now, ours = -out[::-1], False
    for _ in range(PLIES):
        outs, acts = moves(now)
        if len(outs) == 0:
            break
        i = int(np.flatnonzero(acts == engine.search(now, max_nodes=NODES)[0])[0]) if len(outs) > 1 else 0
        lost = _worth(now, -1) - _worth(outs[i], -1)  # by the side that does not move
        given, taken = (given, taken + lost) if ours else (given + lost, taken)
        now, ours = -outs[i][::-1], not ours
        if given and taken >= given:
            return False
    return given > taken
