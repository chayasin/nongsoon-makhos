"""
Play styles: one strong engine, several personalities.

The deep search (makhos/engine/alphabeta.py) finds the strongest move, which is what Master plays. The other
styles may play a move they like better if a search of the same depth says it is nearly as good.
Scores are in hundredths of a man for the side to move. The limits are win chances, converted from
scores, so a man counts for little when far ahead and for a lot in an even game. A proven win is
never traded for an unproven one, and a proven loss is never chosen while something else is possible.

Flair depends on the situation: `level_drop` is the limit while level or behind, and it grows to
`max_drop` as the position becomes clearly better (LEVEL to AHEAD).

Trickster likes, from makhos/play/umbrella.py, the ทิ้งร่ม (the opponent is made to capture into a king, which we then take
back) and shots (a piece given to take two or more back at once), and sacrifices of several pieces or a king. It also steers. When none of them works now, it looks at the moves close to the best and
prefers the one after which one of these is most likely to be there within its next two turns;
see _prospect() for how likely is judged.

The network has one small job: its policy tells Explorer which moves are usual.
"""
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from typing import Optional

import numpy as np

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import DECIDED, WIN, hash_board, outlook
from makhos.play import cool, groups, signature, skill
from makhos.play.board import moves, play, previous_hashes, to_vector
from makhos.play.sacrifice import Sacrifice, analyse
from makhos.play.chains import Chain, find_chains
from makhos.play.sen import is_sen
from makhos.play.shown import COOL, draw
from makhos.play.taste import taste
from makhos.play.umbrella import find as find_shots
from makhos.play.umbrella import find_grand, find_rom

DEFAULT_NODES = 50000  # difficulty
MAX_WIN_PLIES = 48  # a sacrifice may slow a proven win down to this: the capture restarts the count to the 50-ply draw
OPENING_PIECES = 14  # moves are varied while at least this many pieces are left
MAX_CHECKS = 3  # moves given a full-depth check per turn
LONG_CHAIN = 3  # sacrifices in a forced win that count as much as a ทิ้งร่ม

# Win chance is 1 / (1 + exp(-score / SCORE_SCALE)); measured with `python -m makhos.measure.styles --calibrate`
SCORE_SCALE = 40

# With a time limit: parts of the time that is left for the first look at the best move, for the scores of all moves and for checking one
# trick. Whatever the tricks do not need goes back to the best move, which goes on where it stopped.
FIRST_SHARE, SCORES_SHARE, CHECK_SHARE = 0.5, 0.25, 0.6
LEAST = 0.02  # seconds a search always gets
NO_LIMIT = 2 ** 31 - 1  # nodes

CONTEMPT = ((-150, 0), (0, 10), (100, 20))  # how much stronger we are (rating): by how much we dislike a draw, in hundredths of a man
LEVEL, AHEAD = 0.55, 0.80  # win chances between which a style's limit grows from level_drop to max_drop

# Steering: a fixed number of small searches, so its cost does not grow with the difficulty
STEER_MIN_NODES = 50000  # no steering below this
STEER_NODES = 1000  # for each of the small searches
STEER_MOVES = 6  # moves compared, including the best one
STEER_REPLIES = 5  # most likely answers looked at after each
STEER_GAIN = 0.05  # the chance of a sacrifice must rise by this much to leave the best move
COOL_GAIN = 0.4  # beauty (makhos/play/cool.py) that must be expected on top to leave the best move
STEER_TURNS = 2  # of our turns looked ahead
STEER_LATER = (2, 3)  # moves and answers compared for the turns after the next
STEER_DISCOUNT = 0.8  # a sacrifice one turn later counts this much
PRESSURE_NODES = 3000  # for scoring the opponent's answers to one move
PRESSURE_MOVES = 5  # unusual moves compared
REPLY_SCALE = 25  # an answer this much worse than the best is e times less likely


@dataclass(frozen=True)
class Style:
    name: str
    description: str
    max_drop: float = 0.0  # win chance it may give up on one move
    max_margin: int = 10 ** 6  # and never more than this much score
    min_chance: float = 0.40  # never leaves the best move for one with a lower win chance than this
    variety: int = 5  # score it may give up for a different opening move; 0 always repeats
    level_drop: Optional[float] = None  # win chance it may give up while level or behind; None: max_drop
    steer: float = 0.0  # win chance it may give up to make a big sacrifice more likely soon; 0 never steers
    steer_margin: int = 15  # and never more than this much score while level or behind
    target: Optional[int] = None  # rival: score it steers back to when it is further ahead; below 0 helps the player
    unusual: float = 0.35  # explorer: policy probability relative to the most usual move
    sen: Optional[int] = None  # trickster, risky: score it may give up for a เซ่น, a sacrifice that takes nothing back; None: never
    rare: float = 0.0  # explorer: win chance a move that nobody would expect is worth more than a usual one, when choosing between them
    cool: int = 0  # turns that the compiled cool search looks ahead when steering; 0 uses the older two-turn look
    sen_point: bool = False  # only a เซ่น whose point can be seen soon: a king, a man nobody can stop, or a block
    groups: int = 0  # trickster: score it may give up for a move that builds a group of pieces with a trick in it (makhos/play/groups.py), when it finds nothing better
    group_gain: float = 0.15  # how much better the promise of that move has to be than that of the best one
    chance: bool = False  # trickster: draw between the cool moves on the board (makhos/play/shown.py) instead of always playing the biggest
    pressure: float = 0.0  # explorer: how much it values answers that look natural but are mistakes; 0 ignores them


STYLES = {s.name: s for s in (
    Style('master', 'Plays the strongest move it can find.'),
    Style('explorer', 'Plays sound moves that few would expect.', max_drop=0.10, max_margin=22, pressure=1.0, rare=0.25),
    Style('annoying', 'Gives pieces away whenever it can get away with it.', max_drop=0.30, level_drop=0.12,
          min_chance=0.38),
    Style('trickster', 'Plays normally until a ทิ้งร่ม, a shot or a sacrifice of several pieces or a king works.', max_drop=0.40, level_drop=0.06,
          min_chance=0.42, steer=0.05, steer_margin=8, sen=3, cool=3, chance=True),
    Style('risky', 'Gambles on tricks even when they may lose the game, and plays strange moves in between.', max_drop=0.55, level_drop=0.28,
          min_chance=0.20, steer=0.20, steer_margin=35, sen=60),
    Style('rival', 'Adapts to how well you play, so that you always have a chance to beat it.', target=-30),
)}
RISKY_STRANGE = {'max_drop': 0.08, 'max_margin': 18}  # limits for Risky's strange moves; Explorer has its own
NEAR = 5  # score he may give up to play something quiet instead of a trick this person has just seen
RIVAL_SLACK = 20  # further ahead of its target than this, Rival gives some of it back
RIVAL_STEP = 60  # at most this much on one move
TRICKY = ('trickster', 'risky')  # styles that look for ทิ้งร่ม, shots and big sacrifices


@dataclass
class Decision:
    move: list  # engine path, for MakhosState.make_move
    action: int
    state: object  # the game after the move
    style: str
    reason: str  # 'only move', 'book', 'strongest', 'variety', 'unusual', 'steering', 'tempting', 'trap', 'umbrella' (ทิ้งร่ม), 'shot', 'sacrifice', 'group' or 'combination'
    score: Optional[int] = None
    drop: int = 0  # score given up compared with the best move
    depth: int = 0
    sacrifice: Optional[Sacrifice] = None  # what the move gives away, if anything
    trick: tuple = ()  # names of a cool move that do not hang on the rest of the board, for Shown.note()

    def summary(self):
        """Plain values for JSON."""
        sac = self.sacrifice if self.sacrifice and self.sacrifice.real else None
        return {
            'style': self.style, 'reason': self.reason, 'score': self.score, 'drop': self.drop, 'depth': self.depth,
            'win_chance': None if self.score is None else win_chance(self.score),
            'sacrifice': sac and {'kind': sac.kind, 'beautiful': sac.beautiful, **asdict(sac.line)},
        }


REPEATS_FROM = 4  # a position can only come back after four moves without a capture or a man's move


def win_chance(score):
    """Rough expected result (a draw counts as half) for a score."""
    if abs(score) > DECIDED:
        return float(score > 0)
    return 1 / (1 + math.exp(-score / SCORE_SCALE))


def get_style(style, **limits):
    """Look up a style by name; keyword arguments override its limits."""
    if not isinstance(style, Style):
        if style not in STYLES:
            raise ValueError(f"unknown style '{style}', expected one of {', '.join(STYLES)}")
        style = STYLES[style]
    return replace(style, **limits)


class _Judging:
    """The engine for Master: it judges the moves first and then chooses how deep to look at each. Everybody else asks for ordinary searches."""

    def __init__(self, engine):
        self.engine = engine

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def search(self, *args, **options):
        return self.engine.search(*args, **options, look=True)

    def analyse(self, *args, **options):
        return self.engine.analyse(*args, **options, look=True)


class _Timed:
    """The engine during one choice with a time limit; every search ends when its share of the time is over."""

    def __init__(self, engine, seconds):
        self.engine, self.end = engine, time.perf_counter() + seconds
        self.until = self.end

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def left(self):
        return self.end - time.perf_counter()

    def share(self, part):
        self.until = time.perf_counter() + part * max(0, self.left())

    def late(self):
        return time.perf_counter() > self.until

    def _now(self):
        return max(LEAST, self.until - time.perf_counter())

    def search(self, board, max_nodes=NO_LIMIT, max_depth=60, previous=(), **more):
        return self.engine.search(board, max_nodes, max_depth, previous, seconds=self._now(), **more)

    def analyse(self, board, max_nodes=NO_LIMIT, max_depth=60, previous=(), **more):
        found = self.engine.analyse(board, max_nodes, max_depth, previous, seconds=self._now(), **more)
        return found if found[2] else self.engine.analyse(board, max_nodes=200000, max_depth=1, previous=previous, **more)  # too late: a glance


def _share(engine, part):
    if isinstance(engine, _Timed):
        engine.share(part)


def choose(state, style, engine, nodes=DEFAULT_NODES, usual=None, rng=None, past=None, keep=False, seconds=None, trouble=None, book=None, shown=None, contempt=0):
    """
    Choose a move for the side to move.

    engine  AlphaBeta, or anything with the same reset(), search() and analyse()
    nodes   difficulty; independent of the style
    usual   usual(board) -> 1024 policy logits; Explorer plays like Master without it, and Risky only plays its tricks
    past    states of this game, oldest first, ending with `state`; Rival adapts to the player with it
    keep    use what earlier searches of this engine left in its cache; stronger, so not for the easy levels
    seconds think this long; `nodes` is then only an upper limit (NO_LIMIT) for a single search. A trick that is found early ends it sooner
    trouble (score, more seconds): think that much longer if the best move is worse than this score
    book    makhos/play/book.py: Master plays its opening moves from it; the other styles do not look at it
    shown   makhos/play/shown.py: what this person has already seen of Trickster; it comes less often for a while
    contempt what we dislike a draw by, in hundredths of a man, see `dislike_of_draws`. The scores in the Decision do not show it
    """
    style = get_style(style)
    rng = rng or random
    board = to_vector(state.board, state.current_player)
    outs, acts = moves(board)
    if len(acts) == 0:
        raise ValueError("no legal moves")
    if len(acts) == 1:
        move, new = play(state, outs[0])
        return Decision(move, int(acts[0]), new, style.name, 'only move')
    known = book.pick(board, rng) if book and style.name == 'master' else None
    if known and known[0] in acts:
        move, new = play(state, outs[acts.tolist().index(known[0])])
        return Decision(move, known[0], new, style.name, 'book', known[1])

    if style.name == 'rival' and past:
        style = replace(style, target=style.target + skill.target(skill.mistakes(engine, past, -state.current_player)))
    previous = previous_hashes(state)
    if not keep or len(previous) >= REPEATS_FROM:  # stored scores do not know which positions have already occurred
        engine.reset()
    if style.name == 'master' and getattr(engine, 'judges', False):
        engine = _Judging(engine)
    if seconds is not None:
        engine = _Timed(engine, seconds)
        if style.name != 'master' or style.variety and np.count_nonzero(board) >= OPENING_PIECES:
            engine.share(FIRST_SHARE)
    best, best_score, depth = _strongest(engine, board, acts, nodes, previous, contempt)
    if seconds is not None and trouble and -DECIDED <= best_score < trouble[0]:
        engine.end += trouble[1]
    sacrifices = analyse(board)
    roms, shots = (find_rom(board), {**find_shots(board), **find_grand(board)}) if style.name in TRICKY else ({}, {})
    if style.name in TRICKY and getattr(engine, 'table', None) is not None:
        for i, chain in find_chains(engine.table, board).items():
            if i not in shots or shots[i].size < chain.size:
                shots[i] = chain

    def think_on():
        """Spend the time that is left on the best move."""
        nonlocal best, best_score, depth
        if seconds is None or engine.left() < 0.1 * seconds or abs(best_score) > DECIDED:
            return
        engine.share(1)
        found = _strongest(engine, board, acts, nodes, previous, contempt)
        if found[2] >= depth:
            best, best_score, depth = found

    def decide(i, new, reason, score, trick=()):
        move, new = play(state, outs[i]) if new is None else new
        told = _shown(score, contempt)
        return Decision(move, int(acts[i]), new, style.name, reason, told, max(0, best_score - score), depth,
                        sacrifices.get(i), trick or (_beauty(board, i)[1] if reason in COOL else ()))

    table = getattr(engine, 'table', None)
    if np.count_nonzero(board) <= tb.MAX_PIECES and table is not None:
        i, reason, score = _exact(style, board, outs, table, sacrifices, roms, shots, previous, rng,
                                  state.moves_without_capture, shown, acts)
        if i is not None:
            return decide(i, None, reason, score)
        return decide(best, None, 'strongest', best_score)
    if style.target is not None and style.target + RIVAL_SLACK < best_score <= DECIDED:
        _share(engine, SCORES_SHARE)
        scores, _ = _score_all(engine, board, nodes, previous, contempt)
        lowest = max(style.target - RIVAL_SLACK // 2, best_score - RIVAL_STEP)
        near = [i for i in range(len(acts)) if i != best and lowest <= scores[i] < best_score - 5]
        # a sacrifice is the most tempting way to give something back; otherwise come as close to the target as possible
        near.sort(key=lambda i: (not (i in sacrifices and sacrifices[i].real), abs(int(scores[i]) - style.target)))
        for i in near[:MAX_CHECKS]:
            new = play(state, outs[i])
            score = _check(engine, new[1], nodes, depth, contempt)
            if score is not None and lowest <= score <= best_score:
                return decide(i, new, 'tempting', score)
    liked = _liked(style, best_score, board, acts, sacrifices, roms, shots, usual)
    if best_score < -DECIDED or np.count_nonzero(board) <= tb.MAX_PIECES:
        liked = []  # hold out as long as possible
    scores = None
    if liked:
        _share(engine, SCORES_SHARE)
        scores, _ = _score_all(engine, board, nodes, previous, contempt)
        _share(engine, 1)
        # this look is less deep, so it only sorts out the moves worth a proper check
        top = int(scores.max())
        liked = [i for i in liked if i == best or _proven(shots.get(i)) or _allowed(int(scores[i]), top, style)]
        if style.name != 'explorer':
            liked.sort(key=lambda i: (_size(sacrifices.get(i), roms.get(i), shots.get(i)), scores[i]), reverse=True)

    hard = {}  # win chance the opponent is expected to lose with a natural answer
    if style.pressure and style.name == 'explorer' and liked:
        near = sorted(liked, key=lambda i: -scores[i])[:PRESSURE_MOVES]
        hard = {i: _pressure(engine, outs[i], usual) for i in near}
        if style.rare:
            logits = usual(board)[acts]
            for i in near:  # full worth at a thousandth of the favourite move's probability
                hard[i] += style.rare / style.pressure * min(1.0, float(logits.max() - logits[i]) / 6.9)
        liked = sorted(near, key=lambda i: -(win_chance(int(scores[i])) + style.pressure * hard[i]))

    accepted = []
    for i in liked[:MAX_CHECKS]:
        if i == best:
            score, new = best_score, None
        else:
            new = play(state, outs[i])
            score = _check(engine, new[1], nodes, depth, contempt)
            if _proven(shots.get(i)):  # the search may not see the end of a long chain
                score = max(WIN - MAX_WIN_PLIES, score or 0)
            if score is None or not _allowed(score, best_score, style):
                continue
        sen = style.name in TRICKY and i not in roms and i not in shots and sacrifices[i].kind == 'sacrifice'
        if sen and (style.sen is None or best_score - score > style.sen or not is_sen(engine, board, outs[i], pointed=style.sen_point)):
            if not sacrifices[i].beautiful:
                continue
            sen = False
        reason = ('unusual' if style.name == 'explorer' else 'sen' if sen else 'umbrella' if i in roms else 'shot' if i in shots
                  else sacrifices[i].kind)
        accepted.append((i, new, reason, score))
        if style.name != 'explorer' and not style.chance:
            break  # sorted by preference
    if style.chance and accepted:
        options = []
        for i, new, reason, score in accepted:
            beauty, names = _beauty(board, i, score, sacrifices.get(i), roms.get(i), shots.get(i))
            options.append(((i, new, reason, score, names), beauty))
        k = draw([(beauty, board, int(acts[o[0]]), o[4]) for o, beauty in options], shown, rng)
        if k is not None:
            return decide(*options[k][0])
        kept = next((o for o, _ in options if o[0] == best), None)
        if kept:  # the best move is a trick: something quiet only if it is as good
            return _instead(engine, state, outs, scores, {o[0] for o, _ in options}, best_score, nodes, depth, decide, contempt) or decide(*kept)
        accepted = []
    if accepted and hard:
        return decide(*max(accepted, key=lambda a: win_chance(a[3]) + style.pressure * hard[a[0]]))
    if accepted:
        return decide(*rng.choice(accepted))
    if style.steer and nodes >= STEER_MIN_NODES and abs(best_score) <= DECIDED and np.count_nonzero(board) > tb.MAX_PIECES + 1:
        if scores is None:
            _share(engine, SCORES_SHARE)
            scores, _ = _score_all(engine, board, nodes, previous, contempt)
        _share(engine, 1)
        i = _steer(engine, style, outs, scores, best, board)
        if i != best:
            new = play(state, outs[i])
            score = _check(engine, new[1], nodes, depth, contempt)
            if score is not None and _may_steer(score, best_score, style):
                return decide(i, new, 'steering', score)
    if style.name == 'risky' and usual is not None and abs(best_score) <= DECIDED:  # no trick now: play like a bold Explorer
        if scores is None:
            _share(engine, SCORES_SHARE)
            scores, _ = _score_all(engine, board, nodes, previous, contempt)
        bold = get_style('explorer', **RISKY_STRANGE)
        strange = [i for i in _liked(bold, best_score, board, acts, {}, {}, {}, usual)
                   if i != best and _allowed(int(scores[i]), int(scores.max()), bold)]
        for i in strange[:MAX_CHECKS]:  # the least usual first
            new = play(state, outs[i])
            score = _check(engine, new[1], nodes, depth, contempt)
            if score is not None and _allowed(score, best_score, bold):
                return decide(i, new, 'unusual', score)
    if style.groups and abs(best_score) <= DECIDED and np.count_nonzero(board) > tb.MAX_PIECES + 1:
        if scores is None:
            _share(engine, SCORES_SHARE)
            scores, _ = _score_all(engine, board, nodes, previous, contempt)
        near = [i for i in np.argsort(-scores).tolist() if i != best and scores[i] >= scores.max() - style.groups]
        value = {i: groups.promise(engine, outs[i]) for i in [best] + near}
        for i in sorted(near, key=lambda i: (-value[i], -scores[i]))[:MAX_CHECKS]:
            if value[i] < value[best] + style.group_gain:
                break
            new = play(state, outs[i])
            score = _check(engine, new[1], nodes, depth, contempt)
            if score is not None and score >= best_score - style.groups:
                return decide(i, new, 'group', score)
    slack = style.variety
    if slack and np.count_nonzero(board) >= OPENING_PIECES and abs(best_score) <= DECIDED:
        # near-equal opening moves, so that a lost game cannot simply be replayed
        if scores is None:
            _share(engine, SCORES_SHARE)
            scores, _ = _score_all(engine, board, nodes, previous, contempt)
        near = [i for i in range(len(acts)) if i != best and scores[i] >= scores.max() - slack]
        rng.shuffle(near)
        choices = [(best, None, best_score)]
        for i in near[:MAX_CHECKS - 1]:
            new = play(state, outs[i])
            score = _check(engine, new[1], nodes, depth, contempt)
            if score is not None and score >= best_score - slack:
                choices.append((i, new, score))
        i, new, score = rng.choice(choices)
        if i != best:
            return decide(i, new, 'variety', score)
    think_on()
    return decide(best, None, 'strongest', best_score)


def _beauty(board, i, score=0, sac=None, rom=None, shot=None):
    """(beauty on the scale of makhos/play/taste.py, names that do not hang on the rest of the board) of a trick."""
    found = next((t for t in signature.tricks(board, i) if not t['cut']), None)
    names = (f"{found['pattern'] & (1 << 64) - 1:x}",) if found else ()
    if _proven(shot) and shot.given >= LONG_CHAIN:
        return taste(shot.given, 0, False, score), names
    if found:
        return taste(found['given'], found['big'], found['kind'] == 'rom', score), names
    trick = rom or (None if _proven(shot) else shot)
    if trick:
        return taste(trick.given, trick.taken, rom is not None, score), names
    given = shot.given if shot else sac.line.deepest + 2 * sac.line.king_down if sac else 0
    return taste(given, 0, False, score), names


def _instead(engine, state, outs, scores, cool_moves, best_score, nodes, depth, decide, contempt=0):
    """A quiet move about as good as the best one, which is a trick he does not want to show this time, or None."""
    if scores is None or best_score > DECIDED:
        return None
    near = [i for i in np.argsort(-scores).tolist() if i not in cool_moves and scores[i] >= scores.max() - NEAR]
    for i in near[:MAX_CHECKS - 1]:
        new = play(state, outs[i])
        score = _check(engine, new[1], nodes, depth, contempt)
        if score is not None and score >= best_score - NEAR:
            return decide(i, new, 'variety', score)


def _exact(style, board, outs, table, sacrifices, roms, shots, previous, rng, clock=0, shown=None, acts=()):
    """
    Fun where every result is known: (index, reason, score), or (None, None, None) to play the engine's move.
    Won: a sacrifice that still wins, however long it takes within the draw rule, or a detour towards one. Drawn: every style sets the trap with the most losing answers.
    """
    values = [int(tb.child_value(table, out)) for out in outs]  # for the opponent: < 0 lost in -v - 1 plies, 0 drawn
    if min(values) < 0:
        if style.name not in (*TRICKY, 'annoying'):
            return None, None, None
        fun = [i for i, v in enumerate(values) if v < 0 and -v <= MAX_WIN_PLIES
               and (i in roms or i in shots or (i in sacrifices and sacrifices[i].real))]
        if not fun:
            i = _detour(style, outs, values, table, previous, clock)
            return (None, None, None) if i is None else (i, 'steering', WIN + values[i])
        if style.chance:
            looks = [_beauty(board, i, WIN + values[i], sacrifices.get(i), roms.get(i), shots.get(i)) for i in fun]
            k = draw([(beauty, board, int(acts[i]), names) for i, (beauty, names) in zip(fun, looks)], shown, rng)
            if k is None:
                return None, None, None
            fun = [fun[k]]
        i = max(fun, key=lambda i: (_size(sacrifices.get(i), roms.get(i), shots.get(i)), values[i]))
        reason = 'umbrella' if i in roms else 'shot' if i in shots else sacrifices[i].kind
        return i, reason, WIN + values[i]
    drawn = [i for i, v in enumerate(values) if v == 0]
    if len(drawn) < 2:
        return None, None, None
    seen = set(int(h) for h in previous)
    traps = {i: _trap(table, outs[i]) - (0.5 if hash_board(-outs[i][::-1]) in seen else 0) for i in drawn}
    top = max(traps.values())
    if top <= 0:
        return None, None, None
    return rng.choice([i for i in drawn if traps[i] >= top - 1e-9]), 'trap', 0


def _detour(style, outs, values, table, previous, clock):
    """A quiet winning move after which most answers let us win with a sacrifice, or None. It may not repeat a position."""
    seen, best, chosen = set(int(h) for h in previous), 0.5, None
    for i, out in enumerate(outs):
        reply_view = -out[::-1]
        if values[i] >= 0 or clock + 2 - values[i] > MAX_WIN_PLIES or hash_board(reply_view) in seen:
            continue
        replies, _ = moves(reply_view)
        chances = 0
        for reply in replies:
            ours = -reply[::-1]
            if not (ours > 0).any():
                continue
            options, _ = moves(ours)
            wins = {k for k, o in enumerate(options) if -MAX_WIN_PLIES <= int(tb.child_value(table, o)) < 0}
            offers = {k for k, sac in analyse(ours).items() if sac.real} | set(find_rom(ours)) | set(find_shots(ours))
            chances += bool(wins & offers)
        if len(replies) and chances / len(replies) > best:
            best, chosen = chances / len(replies), i
    return chosen


def _trap(table, out, deeper=True):
    """Share of the opponent's answers to a drawing move that lose, counting half for a trap one turn later."""
    replies, _ = moves(-out[::-1])
    worth = 0.0
    for reply in replies:
        if tb.child_value(table, reply) > 0:  # we win after it
            worth += 1
        elif deeper:
            ours, _ = moves(-reply[::-1])
            worth += 0.5 * max((_trap(table, o, False) for o in ours if tb.child_value(table, o) == 0), default=0)
    return worth / max(1, len(replies))


def dislike_of_draws(ours, theirs):
    """`contempt` against this opponent, from both ratings; None if one is not known."""
    if ours is None or theirs is None:
        return 0
    return int(np.interp(ours - theirs, *zip(*CONTEMPT)))


def _draw(contempt):
    """For a search in which the side to move dislikes a draw by this much. Engines need not know the option as long as it is 0."""
    return {'draw': -contempt} if contempt else {}


def _shown(score, contempt):
    """The score without the dislike of draws."""
    if not contempt or score is None or abs(score) > DECIDED:
        return score
    return 0 if score == -contempt else 2 * score - int(outlook(int(score), -contempt))


def _score_all(engine, board, nodes, previous, contempt=0):
    """(score of each move in moves() order, depth). Raises the node limit until depth 1 is finished."""
    while True:
        _, scores, depth, _ = engine.analyse(board, max_nodes=nodes, previous=previous, **_draw(contempt))
        if depth > 0:
            return scores, depth
        nodes = max(20000, nodes * 10)


def _strongest(engine, board, acts, nodes, previous, contempt=0):
    """(index in moves() order, score, depth) of the best move; much deeper than scoring every move."""
    action, score, depth, _ = engine.search(board, max_nodes=nodes, previous=previous, **_draw(contempt))
    same = np.flatnonzero(acts == action)
    if depth > 0 and len(same) == 1:
        return int(same[0]), int(score), int(depth)
    # too few nodes, or several capture paths with this source and target
    scores, reached = _score_all(engine, board, nodes, previous, contempt)
    i = int(scores.argmax())
    return i, int(scores[i]), int(reached)


def _check(engine, new, nodes, depth, contempt=0):
    """Score of a move from a search of the position after it, as deep as the best move was searched. contempt: ours; there the opponent is to move."""
    if new.is_game_over() == (True, 0):
        return -contempt
    board = to_vector(new.board, new.current_player)
    _share(engine, CHECK_SHARE)
    _, score, reached, _ = engine.search(board, max_nodes=2 * nodes, max_depth=max(1, depth - 1),
                                         previous=previous_hashes(new), **_draw(-contempt))
    if abs(score) <= DECIDED and reached < depth - 2:
        return None
    return -int(score)


def _allowed(score, best, style):
    if score >= best:
        return True
    if best > DECIDED:
        return score >= WIN - MAX_WIN_PLIES  # a slower win is still a win
    if score < -DECIDED:
        return False
    chance = win_chance(score)
    return (best - score <= style.max_margin and win_chance(best) - chance <= _max_drop(style, win_chance(best))
            and chance >= style.min_chance)


def _max_drop(style, chance):
    """Win chance the style may give up when the best move has this win chance."""
    if style.level_drop is None or style.level_drop >= style.max_drop:
        return style.max_drop
    ahead = min(1.0, max(0.0, (chance - LEVEL) / (AHEAD - LEVEL)))
    return style.level_drop + ahead * (style.max_drop - style.level_drop)


def _may_steer(score, best, style):
    if abs(best) > DECIDED or abs(score) > DECIDED:
        return score >= best
    chance = win_chance(best)
    return chance - win_chance(score) <= style.steer and (chance >= AHEAD or best - score <= style.steer_margin)


def _steer(engine, style, outs, scores, best, board=None):
    """Index of the move close to the best with the best prospect of a big sacrifice soon."""
    near = [i for i in np.argsort(-scores).tolist() if i != best and _may_steer(int(scores[i]), int(scores.max()), style)]
    if not near:
        return best
    if style.cool:
        near = [best] + near[:STEER_MOVES - 1]
        beauty = cool.expected(engine, [outs[i] for i in near], int(style.cool))
        k = max(range(len(near)), key=lambda k: (beauty[k], scores[near[k]]))
        return near[k] if beauty[k] >= beauty[0] + COOL_GAIN else best
    prospects = {i: _prospect(engine, style, outs[i], STEER_REPLIES, STEER_TURNS) for i in [best] + near[:STEER_MOVES - 1]}
    top = max(prospects, key=lambda i: (prospects[i], scores[i]))
    return top if prospects[top] >= prospects[best] + STEER_GAIN else best


def _prospect(engine, style, out, replies=STEER_REPLIES, turns=1):
    """
    Chance (0 to 1) that a sound big sacrifice will be there within `turns` of our turns after the move to `out`.

    A small search scores the opponent's answers, and an answer is taken to be e times less likely for
    every REPLY_SCALE it is worse than the best. After each answer, a big sacrifice counts if it passes
    the style's own limits in another small search. If none does, the best prospect among our moves
    close to the best counts instead, times STEER_DISCOUNT.
    """
    board = -out[::-1]
    answers, _ = moves(board)
    if len(answers) == 0:
        return 0.0
    if len(answers) == 1:
        likely = np.ones(1)
    else:
        scores, _ = _score_all(engine, board, STEER_NODES, ())
        likely = np.exp(np.maximum(scores - scores.max(), -20 * REPLY_SCALE) / REPLY_SCALE)
        likely /= likely.sum()
    total = 0.0
    for k in np.argsort(-likely)[:replies]:
        ours = -answers[k][::-1]
        if likely[k] < 0.02 or np.count_nonzero(ours) <= tb.MAX_PIECES:
            continue  # too unlikely, or played exactly, without style
        big = _big(analyse(ours, limit=500), find_rom(ours), {**find_shots(ours), **find_grand(ours, 3, 1000)})
        if not big and turns == 1:
            continue
        nexts, _ = moves(ours)
        if len(nexts) == 0:
            continue
        scores = _score_all(engine, ours, STEER_NODES, ())[0]
        top = int(scores.max())
        if top >= -DECIDED and any(_allowed(int(scores[i]), top, style) for i in big):
            total += float(likely[k])
        elif turns > 1 and abs(top) <= DECIDED:
            near = [i for i in np.argsort(-scores) if _may_steer(int(scores[i]), top, style)][:STEER_LATER[0]]
            total += float(likely[k]) * STEER_DISCOUNT * max(
                _prospect(engine, style, nexts[i], STEER_LATER[1], turns - 1) for i in near)
    return total


def _pressure(engine, out, usual):
    """
    Win chance the opponent can be expected to lose with the answer to the move to `out`.

    An answer counts by how natural the network finds it and, so that plain blunders do not count,
    by how good it looks to a very small search.
    """
    board = -out[::-1]
    answers, acts = moves(board)
    if len(answers) < 2:
        return 0.0
    logits = usual(board)[acts]
    glance, _ = _score_all(engine, board, STEER_NODES // 4, ())
    scores, _ = _score_all(engine, board, PRESSURE_NODES, ())
    looks = logits - logits.max() + np.maximum(glance - glance.max(), -20 * REPLY_SCALE) / REPLY_SCALE
    likely = np.exp(looks - looks.max())
    chances = np.array([win_chance(int(x)) for x in scores])
    return float((likely / likely.sum() * (chances.max() - chances)).sum())


def danger(engine, state):
    """
    How hard a position is for the side to move: (win chance it can be expected to lose with a natural answer,
    chance that it answers with a mistake that allows a big sacrifice). A few small searches, about 0.1 s.
    """
    hard, traps = _danger(engine, state)
    return hard, sum(p for p, _ in traps)


def dodged(engine, before, after):
    """Whether the move from `before` to `after` avoided a mistake, natural or not, that allowed a big sacrifice."""
    side = before.current_player
    played = to_vector(after.board, side)
    _, traps = _danger(engine, before, natural=0)
    return bool(traps) and not any(np.array_equal(played, out) for _, out in traps)


def _spree(engine, board, plies=9):
    """Whether our best play from here gives something first and then takes three or more pieces, or takes in three turns."""
    given = taken = rounds = 0
    ours, first = True, None
    for _ in range(plies):
        outs, acts = moves(board)
        if len(outs) == 0:
            break
        i = int(np.flatnonzero(acts == engine.search(board, max_nodes=PRESSURE_NODES)[0])[0]) if len(outs) > 1 else 0
        lost = int((board < 0).sum() - (outs[i] < 0).sum())
        if lost and first is None:
            first = ours
        if ours:
            taken, rounds = taken + lost, rounds + (lost > 0)
        else:
            given += lost
        board, ours = -outs[i][::-1], not ours
    return first is False and given > 0 and taken > given and (taken >= 3 or rounds >= 3)


def _danger(engine, state, natural=0.05):
    """(win chance expected to be lost, [(chance of the answer, board after it)] for mistakes that allow a big sacrifice)"""
    board = to_vector(state.board, state.current_player)
    answers, _ = moves(board)
    if len(answers) < 2 or np.count_nonzero(board) <= tb.MAX_PIECES:
        return 0.0, []
    glance, _ = _score_all(engine, board, STEER_NODES // 4, ())
    scores, _ = _score_all(engine, board, PRESSURE_NODES, ())
    likely = np.exp(np.maximum(glance - glance.max(), -20 * REPLY_SCALE) / REPLY_SCALE)
    likely /= likely.sum()
    chances = np.array([win_chance(int(x)) for x in scores])
    lost = chances.max() - chances
    traps = []
    worse = (lost >= 0.12) | (scores.max() - scores >= 60)  # the score also counts when they are behind anyway
    for k in np.flatnonzero(worse & (likely >= natural)):
        ours = -answers[k][::-1]
        big = _big(analyse(ours, limit=500), find_rom(ours), {**find_shots(ours), **find_grand(ours, 3, 1000)})
        if big:
            after = _score_all(engine, ours, PRESSURE_NODES, ())[0]
            if any(_allowed(int(after[i]), int(after.max()), STYLES['trickster']) for i in big):
                traps.append((float(likely[k]), answers[k]))
                continue
        if _spree(engine, ours):
            traps.append((float(likely[k]), answers[k]))
    return float((likely * lost).sum()), traps


def _liked(style, best_score, board, acts, sacrifices, roms, shots, usual):
    """Moves the style would like to play, most wanted first, before looking at their scores."""
    if style.name == 'explorer' and usual is not None and best_score <= DECIDED:
        logits = usual(board)[acts]
        p = np.exp(logits - logits.max())  # relative to the most usual legal move
        return sorted(np.flatnonzero(p <= style.unusual).tolist(), key=lambda i: p[i])
    if style.name == 'annoying':
        return [i for i, s in sacrifices.items() if s.real]
    if style.name in TRICKY:
        big = _big(sacrifices, roms, shots)
        return big + [i for i, s in sacrifices.items() if style.sen is not None and s.kind == 'sacrifice' and i not in big]
    return []


def _big(sacrifices, roms, shots):
    """What Trickster is after: the ทิ้งร่ม, shots, and sacrifices of several pieces or a king."""
    return sorted({*roms, *shots, *(i for i, s in sacrifices.items() if s.beautiful)})


def _size(sac, rom=None, shot=None):
    """
    How spectacular a move is, for sorting: any ทิ้งร่ม and any winning chain of three or more come first. Of the rest, two men given count 2, a king 3,
    and a shot 2.5 for one man given and two taken, more for three taken or a new king.
    """
    size = sac.line.king_down * 2 + sac.line.deepest if sac else 0
    long = shot.size if _proven(shot) and shot.given >= LONG_CHAIN else 0
    return max(rom.size if rom else 0, long), max(size, shot.size if shot else 0)


def _proven(shot):
    """A chain of sacrifices ends in a win of the endgame table against every defence."""
    return isinstance(shot, Chain)


def policy_of(model):
    """Wrap a network as `usual` for choose()."""
    import torch
    model.eval()
    device = next(model.parameters()).device

    def usual(board):
        with torch.inference_mode():
            logits, _ = model(torch.as_tensor(board[None], dtype=torch.float32, device=device))
        return logits[0].cpu().numpy()
    return usual
