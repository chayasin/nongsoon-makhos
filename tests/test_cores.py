"""Several cores for one search (engine/src/cores.rs)."""
import os
import time

import numpy as np
import pytest

from makhos.engine import rust, tablebase as tb
from makhos.engine.alphabeta import WIN
from tests.test_native import ACTS, OUTS, positions

pytestmark = pytest.mark.skipif(not (rust.native_engine() and os.path.exists(tb.TABLE_PATH)), reason='needs the native engine: ' + rust.BUILD)


@pytest.fixture(scope='module')
def two():
    engine = rust.RustEngine(native=True, six=False, threads=2)
    yield engine
    engine.close()


def test_moves_and_wins(two):
    """Legal moves, and the wins that one core finds are found too: many short searches in a row, where a late helper would do harm."""
    one, wins = rust.RustEngine(native=True, six=False), 0
    for board, past in positions(12):
        n = tb.generate(board, OUTS, ACTS)
        legal = ACTS[:n].tolist()
        one.reset()
        two.reset()
        score = one.search(board, 5000, previous=past)[1]
        action, together, depth, nodes = two.search(board, 5000, previous=past)
        assert action in legal and depth > 0 and nodes <= 5000
        if abs(score) > WIN - 60:
            wins += 1
            assert abs(together) > 15000 and (together > 0) == (score > 0)
        acts, scores, *_ = two.analyse(board, 3000, previous=past)
        assert acts.tolist() == legal and len(scores) == n
    assert wins > 5
    one.close()


def test_the_helpers_end_with_it():
    engine = rust.RustEngine(native=True, six=False, threads=2)
    helper = engine.process.pid
    engine.search(np.array([-1] * 8 + [0] * 16 + [1] * 8, np.int8), 1000)
    engine.process.stdin.close()
    assert engine.process.wait(5) == 0
    time.sleep(1)
    said = os.popen('powershell -NoProfile -Command "(Get-CimInstance Win32_Process).CommandLine"' if os.name == 'nt' else 'ps -eo args').read()
    assert f'makhos-{helper}' not in said


def test_no_such_number():
    with pytest.raises(RuntimeError):
        rust.RustEngine(native=True, six=False, threads=65)
