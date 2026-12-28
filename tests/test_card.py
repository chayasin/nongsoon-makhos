"""The rules, the network and the finder on the graphics card against the project's own on the processor."""
import numpy as np
import pytest

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import AlphaBeta, evaluate
from makhos.play import cool
from makhos.play.board import moves
from makhos.play.sacrifice import forced_line

torch = pytest.importorskip('torch')
from makhos.play import card, card_tricks  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a graphics card')


def played(n, seed):
    """Positions of random games: many captures, and kings later on."""
    rng, found, board = np.random.default_rng(seed), [], None
    while len(found) < n:
        outs = moves(board)[0] if board is not None else ()
        if len(outs) == 0 or len(found) % 90 == 0:
            board = np.array([-1] * 8 + [0] * 16 + [1] * 8, np.int8)
            outs = moves(board)[0]
        board = np.ascontiguousarray(-outs[rng.integers(len(outs))][::-1])
        found.append(board)
    return np.array(found)


def built(n, seed):
    """Any pieces anywhere, a third of them kings."""
    rng, found = np.random.default_rng(seed), []
    while len(found) < n:
        board, k = np.zeros(32, np.int8), rng.integers(2, 17)
        board[rng.permutation(32)[:k]] = rng.choice([1, 2, -1, -2], k, p=[.33, .17, .33, .17])
        if tb.is_legal_position(board):
            found.append(board)
    return np.array(found)


def test_the_same_moves():
    boards = np.concatenate([played(70000, 1), built(50000, 2)])
    b = card.load(boards)
    assert (card.unload(b) == boards).all() and (card.unload(card.turn(b)) == -boards[:, ::-1]).all()
    row, out, src, to = card.moves(b)
    row, out, act, must = row.cpu().numpy(), card.unload(out), (src * 32 + to).cpu().numpy(), card.must_take(b).cpu().numpy()
    order = np.argsort(row, kind='stable')
    out, act = out[order], act[order]
    end = np.cumsum(np.bincount(row, minlength=len(boards)))
    for i, board in enumerate(boards):
        outs, acts = moves(board)
        some = slice(end[i - 1] if i else 0, end[i])
        assert sorted(zip(act[some].tolist(), map(bytes, out[some]))) == sorted(zip(acts.tolist(), map(bytes, outs))), board.tolist()
        assert must[i] == (len(outs) > 0 and (outs[0] < 0).sum() < (board < 0).sum())


def test_the_same_counts():
    """All positions a few half-moves deep, counted with repetitions."""
    start = np.array([-1] * 8 + [0] * 16 + [1] * 8, np.int8)
    kings = np.zeros(32, np.int8)
    kings[[1, 9, 12]], kings[[30, 22, 19]] = (-2, -1, -1), (2, 1, 1)

    def by_hand(board, depth):
        return 1 if depth == 0 else sum(by_hand(np.ascontiguousarray(-o[::-1]), depth - 1) for o in moves(board)[0])
    for board, depth in ((start, 6), (kings, 5)):
        b, counts = card.load(board), []
        for _ in range(depth):
            b = card.turn(card.moves(b)[1])
            counts.append(len(b[0]))
        assert counts == [by_hand(board, d + 1) for d in range(depth)]


def test_the_same_scores():
    engine, boards = AlphaBeta(), np.concatenate([played(1500, 3), built(500, 4)])
    said = card.Net(engine.weights, engine.net)(card.load(boards)).cpu().numpy()
    assert np.abs(said - [evaluate(x, engine.weights, engine.net) for x in boards]).max() <= 1


def test_the_same_tricks():
    engine, boards = AlphaBeta(), played(2500, 5)
    b, net = card.load(boards), card.Net(engine.weights, engine.net)
    row, _, src, to, beauty = card_tricks.split(lambda x: card_tricks.shots(x, net), b)
    card_says = {(i, s * 32 + t): v for i, s, t, v in zip(row.tolist(), src.tolist(), to.tolist(), beauty.tolist())}
    ours = {(i, int(a)): float(v) for i, x in enumerate(boards) for a, v in zip(moves(x)[1], cool.tricks(engine, x)) if v > 0}
    assert len(ours) > 50 and card_says == ours
    row, _, src, to = card_tricks.split(card_tricks.offers, b)
    card_says, ours = set(zip(row.tolist(), (src * 32 + to).tolist())), set()
    for i, x in enumerate(boards):
        outs, acts = moves(x)
        if len(outs) and (outs[0] < 0).sum() == (x < 0).sum():
            lines = [forced_line(x, o) for o in outs]
            lost = {(i, int(a)) for a, y in zip(acts, lines) if y and y.net < 0}
            ours |= lost if len(lost) < len(outs) else set()
    assert len(ours) > 300 and len(ours ^ card_says) < len(ours) / 50  # a man that is crowned and taken at once is counted a little differently


def test_search():
    """A shallow search by hand: all moves, then captures to their end."""
    engine, boards = AlphaBeta(), played(60, 6)

    def by_hand(board, depth):
        outs = moves(board)[0]
        if len(outs) == 0:
            return -card_tricks.WIN
        quiet = (outs[0] < 0).sum() == (board < 0).sum()
        if quiet and depth == 0:
            return evaluate(board, engine.weights, engine.net)
        return max(-by_hand(np.ascontiguousarray(-o[::-1]), depth - quiet) for o in outs)
    said = card_tricks.scores(card.load(boards), card.Net(engine.weights, engine.net), 2).cpu().numpy()
    for x, board in zip(said, boards):
        y = by_hand(board, 2)
        assert abs(x - y) <= 1 or min(abs(x), abs(y)) > 10000 and x * y > 0
