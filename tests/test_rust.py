import os
import random
import shutil
import time

import numpy as np
import pytest

from makhos.engine import rust
from makhos.engine.alphabeta import AlphaBeta, hash_board
from makhos.engine.rules import MakhosState
from makhos.play.board import moves, previous_hashes, to_vector
from makhos.play.styles import choose

pytestmark = pytest.mark.skipif(not (shutil.which('node') and os.path.exists(rust.SMALL_TABLE)), reason='needs node and the small endgame table')


@pytest.fixture(scope='module')
def engines():
    fast = rust.RustEngine(native=False)
    yield AlphaBeta(), fast
    fast.close()


def states(games=6, seed=2):
    rng = random.Random(seed)
    for _ in range(games):
        state = MakhosState()
        for ply in range(60):
            if state.is_game_over()[0]:
                break
            if ply % 7 == 5:
                yield state.clone()
            state.make_move(rng.choice(state.get_legal_moves()))


def test_the_same_judgement_as_python(engines):
    slow, fast, close, total = *engines, 0, 0
    for state in states():
        board, before = to_vector(state.board, state.current_player), previous_hashes(state)
        found = []
        for e in (slow, fast):
            e.reset()
            found.append(e.search(board, 20000, previous=before))
        total += 1
        chance = [1 / (1 + np.exp(-np.clip(f[1], -900, 900) / 45)) for f in found]
        close += abs(chance[0] - chance[1]) < 0.1
        acts, scores, depth, _ = fast.analyse(board, 20000, previous=before)
        assert len(scores) == len(moves(board)[0]) and (acts == moves(board)[1]).all() and depth
    assert total > 20 and close >= 0.9 * total  # integers round, so a few searches take another way


def test_earlier_positions_reach_it(engines):
    for state in states(2):
        before = previous_hashes(state)
        assert [hash_board(b) for b in before.boards] == list(before)
    with pytest.raises(ValueError):
        engines[1].search(np.array([-1] * 8 + [0] * 16 + [1] * 8), 100, previous=[1, 2])


def test_trickster_plays_with_it(engines):
    for state in list(states(2))[:6]:
        d = choose(state, 'trickster', engines[1], nodes=20000)
        assert d.move in state.get_legal_moves()


def test_faster(engines):
    board, spent = to_vector(MakhosState().board, 1), []
    for e in engines:
        e.reset()
        e.search(board, 5000)
        begun = time.perf_counter()
        e.search(board, 600000)
        spent.append(time.perf_counter() - begun)
    assert spent[1] < spent[0] / 1.5, spent


def test_without_node_and_program_the_python_engine_plays(monkeypatch):
    monkeypatch.setattr(rust, 'native_engine', lambda: None)
    monkeypatch.setattr(rust.shutil, 'which', lambda _: None)
    assert type(rust.fast_engine()) is AlphaBeta


def test_python_takes_over_when_it_stops():
    engine, board = rust.RustEngine(), to_vector(MakhosState().board, 1)
    assert engine.search(board, 2000)[2] > 3
    engine.process.kill()
    engine.process.wait()
    assert engine.search(board, 2000)[2] > 3 and engine.process is None
    engine.reset()
    assert engine.analyse(board, 5000)[2] > 0


@pytest.mark.parametrize('kind', ['python', 'node', 'program'])
def test_stops_in_time(engines, kind):
    if kind == 'program' and not rust.native_engine():
        pytest.skip('needs the native engine: ' + rust.BUILD)
    e = engines[0] if kind == 'python' else engines[1] if kind == 'node' else rust.RustEngine(native=True, cache=21)
    board = to_vector(MakhosState().board, 1)
    e.search(board, 1000, seconds=9), e.analyse(board, 1000, seconds=9)  # compile
    for look in (e.search, e.analyse):
        spent = []
        for _ in range(5):
            e.reset()
            begun = time.perf_counter()
            *_, depth, nodes = look(board, 2 ** 31 - 1, seconds=0.4)
            spent.append(time.perf_counter() - begun)
        assert depth > 5 and 0.35 < min(spent) < 0.8  # the quickest: on a full PC even a bare timer can be seconds late
        assert e.search(board, 5000, seconds=9)[3] <= 5000  # the nodes still count
    if kind == 'program':
        e.close()
