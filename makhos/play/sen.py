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
BLOCKED = 2  # moves the opponent has left, at most, for a sacrifice that blocks
SOUND = -20  # lowest score, for the side that gives, at which it is still a เซ่น and not a mistake


def _worth(board, sign):
    side = board * sign
    return int((side == 1).sum() + KING_VALUE * (side == 2).sum())


def _free(board):
    """Whether a man of the side to move can walk to the king row and nobody can stop it."""
    if (board == -2).any():
        return False
    row, column = np.divmod(np.arange(32), 4)
    column = 2 * column + (row % 2 == 0)
    theirs = np.flatnonzero(board < 0)
    for i in np.flatnonzero(board == 1):
        ahead = row[theirs] < row[i]
        if not (ahead & (abs(column[theirs] - column[i]) <= row[i] - row[theirs] + 1)).any():
            return True
    return False


def _point(before, now, ours):
    """What the sacrifice was good for, to be seen on the board `now` (of the side to move, `ours`: that is us): 'king', 'free', 'block' or None."""
    mine = now if ours else np.ascontiguousarray(-now[::-1])
    if (mine == 2).sum() > (before == 2).sum():
        return 'king'
    if _free(mine) and not _free(before):
        return 'free'
    if len(moves(np.ascontiguousarray(-mine[::-1]))[1]) <= BLOCKED:
        return 'block'
    return None


def is_sen(engine, board, out, sound=SOUND, pointed=False):
    """Whether the move that turns `board` into `out` (both seen by the mover) is a เซ่น. Uses the engine's searches.
    pointed: and its point is to be seen on the way (_point), as the project's owner wants it (lab note 43)."""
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
    now, ours, point = -out[::-1], False, None
    for _ in range(PLIES):
        outs, acts = moves(now)
        if len(outs) == 0:
            break
        i = int(np.flatnonzero(acts == engine.search(now, max_nodes=NODES)[0])[0]) if len(outs) > 1 else 0
        lost = _worth(now, -1) - _worth(outs[i], -1)  # by the side that does not move
        given, taken = (given, taken + lost) if ours else (given + lost, taken)
        now, ours = np.ascontiguousarray(-outs[i][::-1]), not ours
        if given and taken >= given:
            return False
        if pointed and point is None and not can_capture(now):
            point = _point(board, now, ours)
    return given > taken and (not pointed or point is not None)
