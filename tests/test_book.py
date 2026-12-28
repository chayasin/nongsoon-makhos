"""The opening book: graph, file and what Master does with it. The search is replaced by a simple rule, so no network is needed."""
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from makhos.engine.rules import MakhosState
from makhos.learn import book
from makhos.play.book import Book


def score_of(board):
    """Any fixed number for a position."""
    return int(np.dot(board, np.arange(32) % 7 + 1)) % 41 - 20


def judge(board):
    return score_of(board), -1, 1


def grown(steps, ours=True):
    g = book.Graph()
    root = g.add(book.start(), score_of(book.start()))
    g.solve()
    for _ in range(steps):
        g.expand(g.next(root, ours), judge)
        g.solve()
    return g, root


def minimax(g, i):
    return max((-minimax(g, k) for k in g.kids[i]), default=-book.WON) if g.kids[i] is not None else g.score[i]


def test_scores_are_passed_back_and_positions_are_joined():
    g, root = grown(120)
    assert g.value[root] == minimax(g, root)
    links = sum(len(g.kids[i]) for i in g.expanded)
    assert len(g.boards) == len({b.tobytes() for b in g.boards}) < links + 1  # some were reached twice


def test_every_move_goes_on_in_the_order():
    rng = random.Random(1)
    for _ in range(30):
        board = book.start()
        for _ in range(60):
            boards, _ = book.replies(board)
            if not len(boards) or np.abs(board).max() == 2:
                break
            assert all(book.order(b) > book.order(board) for b in boards)
            board = rng.choice(boards)


def test_a_proven_loss_is_a_fact_whatever_the_score_says():
    g = book.Graph()
    root = g.add(book.start(), 5)
    boards, actions = book.replies(book.start())
    g.attach(root, boards, actions, [(-100, -1, 1)] + [(-500, 1, 1)] + [(0, -1, 1)] * (len(boards) - 2))
    g.solve()
    assert g.value[root] == 100
    g.low[g.kids[root][0]] = g.high[g.kids[root][0]] = 1  # the move that looked best loses
    g.solve()
    assert g.value[root] == 0 and g.known[0][root] == -1
    for k in g.kids[root]:
        g.low[k] = g.high[k] = 1
    g.solve()
    assert g.value[root] == -book.WON and g.known[1][root] == -1 and not g.open(root)


def test_a_held_position_is_not_worse_than_level():
    assert book.clamp(-70, 0, 1) == 0 and book.clamp(30, 0, 1) == 30
    assert book.clamp(70, -1, 0) == 0 and book.clamp(-30, -1, 0) == -30
    assert book.clamp(3, 1, 1) == book.WON and book.clamp(3, -1, -1) == -book.WON


def narrow_and_wide():
    """Two moves of equal score. After the first, the opponent leaves us one move that holds, after the second all hold."""
    g = book.Graph()
    root = g.add(book.start(), 0)
    g.attach(root, *book.replies(book.start()), [(0, -1, 1)] * 2 + [(60, -1, 1)] * 5)
    for number, k in enumerate(g.kids[root][:2]):
        boards, actions = book.replies(g.boards[k])
        g.attach(k, boards, actions, [(0, -1, 1)] * len(boards))
        for q in g.kids[k]:
            if g.kids[q] is None:
                boards, actions = book.replies(g.boards[q])
                g.attach(q, boards, actions, [(0, -1, 1)] + [(0 if number else 80, -1, 1)] * (len(boards) - 1))
    g.solve()
    return g, root


def test_the_wider_path_is_preferred_at_equal_scores():
    g, root = narrow_and_wide()
    first, second = g.kids[root][:2]
    assert g.value[first] == g.value[second] == 0
    assert g.narrow[1][first] >= book.NARROW[1] and g.narrow[1][second] == 0
    assert g.main_line(root, True)[1] == second
    assert g.choices(root)[0] == (g.actions[root][1], 0)


def test_the_opponents_moves_are_all_kept_and_ours_only_the_good_ones():
    g, root = grown(150)
    found = g.moves_for(root, True)
    assert root in found and all(1 <= len(c) for c in found.values())
    for i, moves in found.items():
        best = max(g.worth(i))
        for action, value in moves:
            k = g.kids[i][g.actions[i].index(action)]
            assert -g.value[k] == value and -g.value[k] - g.narrow[1][k] >= best - book.SLACK
            assert all(q in found for q in g.kids[k] or () if g.kids[q])


def test_it_follows_our_best_move_and_only_near_equal_ones():
    g = book.Graph()
    root = g.add(book.start(), 0)
    g.attach(root, *book.replies(book.start()), [(s, -1, 1) for s in (0, 2, 3, 20, 20, 20, 20)])  # for the opponent: we lose 0, 2, 3 points
    g.solve()
    cost = g.costs(root, True)[0]
    first, second, third = g.kids[root][:3]
    assert cost[first] == book.PLY and cost[second] == book.PLY + 2 * book.OWN + book.SECOND and cost[third] == float('inf')
    theirs = g.costs(root, False)[1]  # the opponent may play them all
    assert theirs[third] == book.PLY + 3 * book.OPPONENT and max(theirs[k] for k in g.kids[root]) < float('inf')


class Engine:
    """Stands in for RustEngine; stops the run after some positions."""

    def __init__(self, most=10 ** 9):
        self.left = most

    def reset(self):
        pass

    def search(self, board, nodes):
        self.left -= 1
        if self.left < 0:
            raise RuntimeError('stopped')
        return 0, score_of(board), 7, nodes

    def prove(self, board, wins, thousands):
        raise AssertionError('no score here is worth a proof')


def test_it_goes_on_where_it_was_stopped(tmp_path):
    path = str(tmp_path / 'book.sqlite')
    with pytest.raises(RuntimeError):
        book.grow(book.File(path, net='a', nodes=1), [Engine(100)], 1, 1, 1)
    before = book.File(path).read()
    assert len(before.expanded) > 5
    with pytest.raises(RuntimeError):
        book.grow(book.File(path, net='a', nodes=1), [Engine(100)], 1, 1, 1)
    after = book.File(path).read()
    assert after.expanded[:len(before.expanded)] == [after.index[before.boards[i].tobytes()] for i in before.expanded]
    assert len(after.expanded) > len(before.expanded)
    again = book.File(path).read(len(before.expanded))
    assert sorted(zip(map(bytes, again.boards), again.value)) == sorted(zip(map(bytes, before.boards), before.value))
    with pytest.raises(SystemExit):  # scores of another network do not belong there
        book.File(path, net='b')


def test_proofs_become_bounds():
    prover = SimpleNamespace(search=lambda b, n: (0, -200, 9, n), prove=lambda b, wins, t: (-1, t))
    assert book.judge(prover, book.start(), 1, 1) == (-200, 0, 1, 9)  # it does not lose
    prover.prove = lambda b, wins, t: (1, t)
    assert book.judge(prover, book.start(), 1, 1) == (-200, -1, -1, 9)
    prover.search = lambda b, n: (0, 200, 9, n)
    assert book.judge(prover, book.start(), 1, 1) == (200, 1, 1, 9)


def test_master_plays_from_the_book_and_trickster_does_not(tmp_path):
    from makhos.play import styles
    g, root = grown(60)
    path = tmp_path / 'book.json'
    text = {''.join(str(x + 2) for x in g.boards[i].tolist()): c for i, c in g.moves_for(root, True).items()}
    path.write_text(json.dumps({'moves': text}))
    known, state = Book(str(path)), MakhosState()
    rng = random.Random(0)
    allowed = {a for a, _ in g.choices(root)}
    assert {styles.choose(state, 'master', None, rng=rng, book=known).action for _ in range(20)} <= allowed
    d = styles.choose(state, 'master', None, rng=rng, book=known)
    assert d.reason == 'book' and d.summary()['style'] == 'master'

    class Asked(Exception):
        pass

    class Searches:
        def reset(self):
            raise Asked
    for style, b in (('trickster', known), ('master', None)):
        with pytest.raises(Asked):
            styles.choose(state, style, Searches(), book=b)
    assert known.pick(np.zeros(32, np.int8)) is None
