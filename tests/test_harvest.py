"""The harvest of the native engine: it changes nothing in the search, and what it gives is right."""
import os

import numpy as np
import pytest

from makhos.engine import rust, tablebase as tb
from makhos.engine.alphabeta import BEST_NET
from tests.test_native import positions

pytestmark = pytest.mark.skipif(not (rust.native_engine() and os.path.exists(tb.TABLE_PATH)), reason='needs the native engine: ' + rust.BUILD)


def test_same_search_with_and_without():
    plain, reaping = rust.RustEngine(BEST_NET, native=True), rust.RustEngine(BEST_NET, native=True, harvest=1, bounds=True)
    for board, past in positions(games=4):  # without a reset in between: what stays in the search table must be the same too
        said, kept = reaping.harvest(board, 5000, past)
        assert said == list(plain.search(board, 5000, previous=past))
        assert reaping.search(board, 3000, previous=past) == plain.search(board, 3000, previous=past)


def test_what_is_kept():
    engine = rust.RustEngine(BEST_NET, native=True, harvest=3)
    outs, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    found = 0
    for board, _ in positions(games=4):
        engine.reset()
        (_, _, _, nodes), kept = engine.harvest(board, 5000)
        found += len(kept)
        assert len({k['board'].tobytes() for k in kept}) == len(kept)
        assert (kept['depth'] >= 3).all() and (kept['kind'] == 1).all() and (kept['ply'] > 0).all() and (kept['nodes'] < nodes).all()
        for k in kept:
            n = tb.generate(k['board'].copy(), outs, acts)
            assert n > 1 and np.count_nonzero(outs[0]) == np.count_nonzero(k['board'])  # a choice of quiet moves
    assert found > 20


def test_limits_only_on_request():
    exact, all_ = (rust.RustEngine(BEST_NET, native=True, harvest=3, bounds=b) for b in (False, True))
    board = next(positions(games=1))[0]
    a, b = exact.harvest(board, 20000)[1], all_.harvest(board, 20000)[1]
    assert set(b['kind']) == {-1, 0, 1} and len(b) > 5 * len(a)
    assert {k['board'].tobytes() for k in a} == {k['board'].tobytes() for k in b if k['kind'] == 1}


def test_off_unless_asked_for():
    with pytest.raises(ValueError):
        rust.RustEngine(BEST_NET, native=False, harvest=3)


def test_many_at_once_are_the_same_as_one_by_one():
    boards = np.array([b for b, _ in positions(games=3)][:40])
    for harvest in (None, 3):
        engine = rust.RustEngine(BEST_NET, native=True, harvest=harvest)
        engine.search(boards[5], 4000)  # must leave no trace
        said, counts, rows = engine.many(boards, 3000)
        assert (counts.sum() > 0) == bool(harvest)
        for b, one, some in zip(boards, said, np.split(rows, np.cumsum(counts)[:-1])):
            engine.reset()
            alone, kept = engine.harvest(b, 3000) if harvest else (list(engine.search(b, 3000)), some)
            assert one.tolist() == alone and np.array_equal(some, kept)
