"""
Chance between cool moves, and what one person has already been shown, so that the same one does not come again too soon. One memory for all of
Trickster's choices.

    shown = Shown(data)                       data: what `save()` gave after this person's last game, or nothing
    shown.weight(board, action)               1 for something new, LEAST for what was shown a game ago; it comes back over later games
    shown.game([(board, action), ...])        after a game: the moves that led to a trick and the trick itself; [] if there was none
    shown.save()                              to keep, a small dictionary for JSON

    shown.note(board, decision)               the same as game() in play: after each of his moves,
    shown.over()                              and once at the end of the game

    draw(options, shown, rng)                 which of several cool moves he plays, or None for none of them

It holds positions, moves and numbers of games, never who the person is: whoever keeps it knows that. Boards are seen by the side to move.
"""
import math

LEAST = 0.05  # weight of what was shown in the game just before
COMES_BACK = 8  # games after which half of the weight that was lost is back
KEPT = 60  # games after which it is forgotten
TASTE = 2.0  # a trick with so much less beauty (makhos/play/taste.py) is drawn e times less often
NOTHING = 0.05  # weight of playing none of them, against 1 for the most beautiful one; more if this person has just seen them all
COOL = 'umbrella', 'shot', 'combination', 'sacrifice', 'sen'  # reasons in makhos/play/styles.py


def name(board, action):
    return ''.join(str(int(x) + 2) for x in board) + ':' + str(int(action))


class Shown:
    def __init__(self, data=None):
        data = data or {}
        self.games, self.last = data.get('games', 0), dict(data.get('last', {}))
        self.now, self.cool = [], False

    def weight(self, board, action, trick=()):
        """
        Between LEAST and 1: how likely it should be drawn again, against something of the same worth that is new.
        trick: other names of it, which do not hang on the rest of the board; the one shown last counts.
        """
        last = max((self.last[n] for n in (name(board, action), *trick) if n in self.last), default=None)
        return 1.0 if last is None else 1 - (1 - LEAST) * 0.5 ** ((self.games - last) / COMES_BACK)

    def note(self, board, decision):
        """After each of his moves in play."""
        if decision.reason == 'book' or decision.reason in COOL:
            self.now += [name(board, decision.action), *decision.trick]
            self.cool |= decision.reason in COOL

    def over(self):
        """Without a cool move there is nothing to remember, not even the moves of the book."""
        names, self.now, self.cool = self.now if self.cool else [], [], False
        self.add(names)
        return names

    def game(self, moves):
        self.add([name(board, action) for board, action in moves])

    def add(self, names):
        """A game later, from what over() returned."""
        self.games += 1
        for n in names:
            self.last[n] = self.games
        self.last = {k: g for k, g in self.last.items() if self.games - g < KEPT}

    def save(self):
        return dict(games=self.games, last=self.last)


def draw(options, shown, rng):
    """
    options: [(beauty, board, action, trick)]. The more beautiful, the likelier, but not always the first; what this person has just seen
    comes seldom. Returns the number of the option, or None: he shows nothing this time. That needs somebody to show it to (shown).
    """
    top, new = max(o[0] for o in options), [shown.weight(*o[1:4]) if shown else 1.0 for o in options]
    weights = [math.exp((o[0] - top) / TASTE) * w for o, w in zip(options, new)]
    nothing = 0.0 if shown is None else max(NOTHING, 1 - max(new))
    return rng.choices([*range(len(options)), None], [*weights, nothing])[0]
