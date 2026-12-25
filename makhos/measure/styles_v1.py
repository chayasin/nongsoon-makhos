"""
The styles before task 10, kept only for comparisons (makhos/measure/styles_versions.py). The current ones are in makhos/play/styles.py.

Play styles: one strong engine, several personalities.

The deep search (makhos/engine/alphabeta.py) finds the strongest move, which is what Master plays. The other
styles may play a move they like better if a search of the same depth says it is nearly as good.
Scores are in hundredths of a man for the side to move. The limits are win chances, converted from
scores, so a man counts for little when far ahead and for a lot in an even game. A proven win is
never traded for an unproven one, and a proven loss is never chosen while something else is possible.

The network has one small job: its policy tells Explorer which moves are usual.
"""
import math
import random
from dataclasses import asdict, dataclass, replace
from typing import Optional

import numpy as np

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import DECIDED, WIN
from makhos.play.board import moves, play, previous_hashes, to_vector
from makhos.play.sacrifice import Sacrifice, analyse

DEFAULT_NODES = 50000  # difficulty
MAX_WIN_PLIES = 50  # a style may slow a proven win down to this; longer ones risk the 50-ply draw
OPENING_PIECES = 14  # moves are varied while at least this many pieces are left
MAX_CHECKS = 3  # moves given a full-depth check per turn

# Win chance is 1 / (1 + exp(-score / SCORE_SCALE)); measured with `python -m makhos.measure.styles --calibrate`
SCORE_SCALE = 40


@dataclass(frozen=True)
class Style:
    name: str
    description: str
    max_drop: float = 0.0  # win chance it may give up on one move
    max_margin: int = 10 ** 6  # and never more than this much score
    min_chance: float = 0.40  # never leaves the best move for one with a lower win chance than this
    variety: int = 5  # score it may give up for a different opening move; 0 always repeats
    unusual: float = 0.35  # explorer: policy probability relative to the most usual move


STYLES = {s.name: s for s in (
    Style('master', 'Plays the strongest move it can find.'),
    Style('explorer', 'Plays sound moves that few would expect.', max_drop=0.05, max_margin=10),
    Style('annoying', 'Gives pieces away whenever it can get away with it.', max_drop=0.25, min_chance=0.25),
    Style('trickster', 'Plays normally until a sacrifice of several pieces or a king works.', max_drop=0.25, min_chance=0.25),
)}


@dataclass
class Decision:
    move: list  # engine path, for MakhosState.make_move
    action: int
    state: object  # the game after the move
    style: str
    reason: str  # 'only move', 'strongest', 'variety', 'unusual', 'sacrifice' or 'combination'
    score: Optional[int] = None
    drop: int = 0  # score given up compared with the best move
    depth: int = 0
    sacrifice: Optional[Sacrifice] = None  # what the move gives away, if anything

    def summary(self):
        """Plain values for JSON."""
        sac = self.sacrifice if self.sacrifice and self.sacrifice.real else None
        return {
            'style': self.style, 'reason': self.reason, 'score': self.score, 'drop': self.drop, 'depth': self.depth,
            'win_chance': None if self.score is None else win_chance(self.score),
            'sacrifice': sac and {'kind': sac.kind, 'beautiful': sac.beautiful, **asdict(sac.line)},
        }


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


def choose(state, style, engine, nodes=DEFAULT_NODES, usual=None, rng=None):
    """
    Choose a move for the side to move.

    engine  AlphaBeta, or anything with the same reset(), search() and analyse()
    nodes   difficulty; independent of the style
    usual   usual(board) -> 1024 policy logits; Explorer plays like Master without it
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

    engine.reset()  # stored scores may depend on repetitions in an earlier game
    previous = previous_hashes(state)
    best, best_score, depth = _strongest(engine, board, acts, nodes, previous)
    sacrifices = analyse(board)

    def decide(i, new, reason, score):
        move, new = play(state, outs[i]) if new is None else new
        return Decision(move, int(acts[i]), new, style.name, reason, score, max(0, best_score - score), depth,
                        sacrifices.get(i))

    liked = _liked(style, best_score, board, acts, sacrifices, usual)
    if best_score < -DECIDED or np.count_nonzero(board) <= tb.MAX_PIECES:
        liked = []  # hold out as long as possible; play exact endgames exactly
    if liked:
        scores, _ = _score_all(engine, board, nodes, previous)
        # this look is less deep, so it only sorts out the moves worth a proper check
        top = int(scores.max())
        liked = [i for i in liked if i == best or _allowed(int(scores[i]), top, style)]
        if style.name != 'explorer':
            liked.sort(key=lambda i: (_size(sacrifices[i]), scores[i]), reverse=True)

    accepted = []
    for i in liked[:MAX_CHECKS]:
        if i == best:
            score, new = best_score, None
        else:
            new = play(state, outs[i])
            score = _check(engine, new[1], nodes, depth)
            if score is None or not _allowed(score, best_score, style):
                continue
        reason = 'unusual' if style.name == 'explorer' else sacrifices[i].kind
        accepted.append((i, new, reason, score))
        if style.name != 'explorer':
            break  # sorted by preference
    if accepted:
        return decide(*rng.choice(accepted))
    if style.variety and np.count_nonzero(board) >= OPENING_PIECES and abs(best_score) <= DECIDED:
        # near-equal opening moves, so that a lost game cannot simply be replayed
        scores, _ = _score_all(engine, board, nodes, previous)
        near = [i for i in range(len(acts)) if i != best and scores[i] >= scores.max() - style.variety]
        rng.shuffle(near)
        choices = [(best, None, best_score)]
        for i in near[:MAX_CHECKS - 1]:
            new = play(state, outs[i])
            score = _check(engine, new[1], nodes, depth)
            if score is not None and score >= best_score - style.variety:
                choices.append((i, new, score))
        i, new, score = rng.choice(choices)
        return decide(i, new, 'strongest' if i == best else 'variety', score)
    return decide(best, None, 'strongest', best_score)


def _score_all(engine, board, nodes, previous):
    """(score of each move in moves() order, depth). Raises the node limit until depth 1 is finished."""
    while True:
        _, scores, depth, _ = engine.analyse(board, max_nodes=nodes, previous=previous)
        if depth > 0:
            return scores, depth
        nodes = max(20000, nodes * 10)


def _strongest(engine, board, acts, nodes, previous):
    """(index in moves() order, score, depth) of the best move; much deeper than scoring every move."""
    action, score, depth, _ = engine.search(board, max_nodes=nodes, previous=previous)
    same = np.flatnonzero(acts == action)
    if depth > 0 and len(same) == 1:
        return int(same[0]), int(score), int(depth)
    # too few nodes, or several capture paths with this source and target
    scores, reached = _score_all(engine, board, nodes, previous)
    i = int(scores.argmax())
    return i, int(scores[i]), int(reached)


def _check(engine, new, nodes, depth):
    """Score of a move from a search of the position after it, as deep as the best move was searched."""
    if new.is_game_over() == (True, 0):
        return 0
    board = to_vector(new.board, new.current_player)
    _, score, reached, _ = engine.search(board, max_nodes=2 * nodes, max_depth=max(1, depth - 1),
                                         previous=previous_hashes(new))
    if abs(score) <= DECIDED and reached < depth - 2:
        return None
    return -int(score)


def _allowed(score, best, style):
    if score >= best:
        return True
    if best > DECIDED:
        return score > WIN - MAX_WIN_PLIES  # a slower win is still a win
    if score < -DECIDED:
        return False
    chance = win_chance(score)
    return (best - score <= style.max_margin and win_chance(best) - chance <= style.max_drop
            and chance >= style.min_chance)


def _liked(style, best_score, board, acts, sacrifices, usual):
    """Moves the style would like to play, most wanted first, before looking at their scores."""
    if style.name == 'explorer' and usual is not None and best_score <= DECIDED:
        logits = usual(board)[acts]
        p = np.exp(logits - logits.max())  # relative to the most usual legal move
        return sorted(np.flatnonzero(p <= style.unusual).tolist(), key=lambda i: p[i])
    if style.name == 'annoying':
        return [i for i, s in sacrifices.items() if s.real]
    if style.name == 'trickster':
        return [i for i, s in sacrifices.items() if s.beautiful]
    return []


def _size(sac):
    """How spectacular a sacrifice is."""
    return sac.line.king_down * 2 + sac.line.deepest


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
