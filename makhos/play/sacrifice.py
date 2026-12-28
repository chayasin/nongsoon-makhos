"""
Sacrifice detection.

Captures are forced, so the material result of a move is found by playing out the captures that
follow it. Each side picks the capture that is best for it in material, and the line stops at the
first position with nothing to capture.

    exchange      pieces are given, and the same worth comes back
    sacrifice     material is still missing when the captures end, and another move would have kept it
    combination   pieces are given first and more comes back; later offers that force the opponent
                  to capture may be part of it (a "shot")
    loss          material is missing, but no other move would have kept more of it
"""
from dataclasses import dataclass

from makhos.play.board import moves

KING_VALUE = 3  # in men
MAX_OFFERS = 2  # further offers after the first move when looking for combinations
NODE_LIMIT = 3000  # positions per move; a combination not proven within it is not reported


@dataclass(frozen=True)
class Line:
    """What the forced captures after a move cost and return, from the mover's side."""
    men_given: int = 0
    kings_given: int = 0
    men_won: int = 0
    kings_won: int = 0
    deepest: int = 0  # largest number of pieces down at any moment
    king_down: bool = False  # a king was given before its worth came back
    wins: bool = False  # the opponent is left without a move

    @property
    def net(self):
        return self.men_won - self.men_given + KING_VALUE * (self.kings_won - self.kings_given)

    @property
    def given(self):
        return self.men_given + self.kings_given

    @property
    def won(self):
        return self.men_won + self.kings_won


@dataclass(frozen=True)
class Sacrifice:
    kind: str  # 'exchange', 'sacrifice', 'combination' or 'loss'
    line: Line

    @property
    def real(self):
        return self.kind in ('sacrifice', 'combination')

    @property
    def beautiful(self):
        """Two or more pieces down, or a king given, before anything makes up for it."""
        return self.real and (self.line.deepest >= 2 or self.line.king_down)


class _LimitReached(Exception):
    pass


class _Solver:
    def __init__(self, board, limit):
        self.left = limit
        self.my_kings = int((board == 2).sum())
        self.their_kings = int((board == -2).sum())

    def tally(self, line, lost, lost_kings, won, won_kings):
        """
        Add captures to a line. Only kings that existed before the move count as kings, so a man
        that promotes and is taken at once counts as a man.
        """
        kings_given = min(line.kings_given + lost_kings, self.my_kings)
        kings_won = min(line.kings_won + won_kings, self.their_kings)
        new = Line(line.given + lost - kings_given, kings_given, line.won + won - kings_won, kings_won)
        return Line(new.men_given, kings_given, new.men_won, kings_won,
                    max(line.deepest, new.given - new.won),
                    line.king_down or (kings_given > 0 and new.net < 0))

    def play(self, board, mine, line, offers):
        """Best line for both sides in material; board is seen by the side to move."""
        self.left -= 1
        if self.left < 0:
            raise _LimitReached
        outs, _ = moves(board)
        if len(outs) == 0:
            return line if mine else Line(**{**line.__dict__, 'wins': True})
        taken = (board < 0).sum() - (outs < 0).sum(1)
        if taken[0] == 0:
            return self.offer(outs, line, offers) if mine and offers else line
        results = []
        for out, n in zip(outs, taken):
            kings = int((board == -2).sum() - (out == -2).sum())
            step = (0, 0, int(n), kings) if mine else (int(n), kings, 0, 0)
            results.append(self.play(-out[::-1], not mine, self.tally(line, *step), offers))
        return max(results, key=_rank) if mine else min(results, key=_rank)

    def offer(self, outs, line, offers):
        """Nothing to capture: stop here, or make another move that the opponent must answer by capturing."""
        best = line
        for out in outs:
            reply = -out[::-1]
            if can_capture(reply):
                best = max(best, self.play(reply, False, line, offers - 1), key=_rank)
        return best


def _rank(line):
    return line.wins, line.net, line.deepest


def can_capture(board):
    outs, _ = moves(board)
    return len(outs) > 0 and (outs[0] < 0).sum() < (board < 0).sum()


def forced_line(board, out, offers=0, limit=NODE_LIMIT):
    """Line after the move that turns `board` into `out` (both seen by the mover), or None if too long."""
    solver = _Solver(board, limit)
    won = int((board < 0).sum() - (out < 0).sum())
    won_kings = int((board == -2).sum() - (out == -2).sum())
    try:
        return solver.play(-out[::-1], False, solver.tally(Line(), 0, 0, won, won_kings), offers)
    except _LimitReached:
        return None


def analyse(board, offers=MAX_OFFERS, limit=NODE_LIMIT):
    """{index in moves(board): Sacrifice} for every legal move that gives something away."""
    outs, _ = moves(board)
    lines = [forced_line(board, out, 0, limit) for out in outs]

    known = [line.net for line in lines if line is not None]
    safest = max(known, default=0)
    found = {}
    for i, (out, line) in enumerate(zip(outs, lines)):
        if line is None or line.given == 0:
            continue
        shot = line
        if offers and not line.wins and can_capture(-out[::-1]):
            shot = forced_line(board, out, offers, limit) or line
        if shot.wins or shot.net > 0:
            kind, line = 'combination', shot
            if shot.deepest == 0:  # won something first and was never down
                kind = 'exchange'
        elif line.net < 0:
            kind = 'sacrifice' if line.net < safest else 'loss'
        else:
            kind = 'exchange'
        found[i] = Sacrifice(kind, line)
    return found
