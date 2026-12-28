"""Conversions between the reference engine (MakhosState) and the 32-vector rules in makhos/engine/tablebase.py."""
import numpy as np

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import hash_board
from makhos.engine.rules import P1


def to_vector(board, player):
    """32-vector from the player's point of view, as MakhosEnv._get_perspective_board()."""
    vec = np.array([board[r][c] for r in range(8) for c in range(8) if (r + c) % 2], dtype=np.int8)
    return vec if player == P1 else np.ascontiguousarray(-vec[::-1])


def moves(board):
    """
    (boards after each move, still in the mover's view; actions), in the order AlphaBeta.analyse uses.
    Capture paths that share source and target have equal actions but different boards.
    """
    out = np.empty((tb.MAX_MOVES, 32), np.int8)
    acts = np.empty(tb.MAX_MOVES, np.int64)
    n = tb.generate(np.ascontiguousarray(board), out, acts)
    return out[:n], acts[:n]


def play(state, out):
    """(engine move, new state) for the legal move that leads to `out`, given in the mover's view."""
    for move in state.get_legal_moves():
        new = state.clone()
        new.make_move(move)
        if np.array_equal(to_vector(new.board, state.current_player), out):
            return move, new
    raise ValueError("no legal move leads to this board")


class Earlier(np.ndarray):
    """Hashes of earlier positions that also carry the boards, for the engine in makhos/engine/rust.py."""
    boards = ()


def previous_hashes(state):
    """
    Earlier positions in the form AlphaBeta expects: oldest first, ending just before the current one.
    The engine keeps counts instead of an ordered list, but the search only compares positions with
    the same side to move, so alternating the sides is enough. 0 fills the gaps.
    """
    now = to_vector(state.board, state.current_player)
    same, other = [], []
    for board, player in state.state_history:
        vec = to_vector(board, player)
        if player != state.current_player:
            other.append(vec)
        elif not np.array_equal(vec, now):
            same.append(vec)
    boards = np.zeros((2 * max(len(same), len(other)), 32), np.int8)  # an empty board has the hash 0
    for i, vec in enumerate(other):
        boards[2 * i + 1] = vec  # the last entry has the opponent to move
    for i, vec in enumerate(same):
        boards[2 * i] = vec
    hashes = np.array([hash_board(b) for b in boards], np.int64).view(Earlier)
    hashes.boards = boards
    return hashes
