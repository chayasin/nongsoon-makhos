"""How well someone is playing, from their latest moves. Rival uses it to choose how much of a chance to leave."""
import numpy as np

from makhos.engine import tablebase as tb
from makhos.play.board import moves, to_vector

NODES = 3000  # per search, two for each move
MOVES = 6  # latest real choices looked at
# (win chance lost per move, score Rival steers to): the weaker the play, the bigger the edge for the player
TARGETS = ((0.00, 25), (0.02, 5), (0.05, -20), (0.10, -45), (0.20, -70))


def mistakes(engine, past, player):
    """Average win chance `player` lost on the latest real choices, or None with fewer than three. past: game states, oldest first."""
    from makhos.play.styles import win_chance
    lost = []
    for before, after in reversed(list(zip(past, past[1:]))):
        if before.current_player != player:
            continue
        board, new = to_vector(before.board, player), to_vector(after.board, -player)
        if len(moves(board)[0]) < 2 or np.count_nonzero(board) <= tb.MAX_PIECES:
            continue
        best = win_chance(int(engine.search(board, max_nodes=NODES)[1]))
        got = 1.0 if after.is_game_over()[0] else win_chance(-int(engine.search(new, max_nodes=NODES)[1]))
        lost.append(min(0.4, max(0.0, best - got)))
        if len(lost) == MOVES:
            break
    return float(np.mean(lost)) if len(lost) >= 3 else None


def target(lost):
    """Score Rival should steer to against a player who loses this much per move. 0 while nothing is known."""
    return 0 if lost is None else int(np.interp(lost, *zip(*TARGETS)))
