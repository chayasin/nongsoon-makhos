"""Proofs of the native engine (engine/src/prove.rs)."""
import os

import numpy as np
import pytest

from makhos.engine import rust, tablebase as tb
from makhos.learn.exact import results
from tests.test_tablebase import random_boards

native = pytest.mark.skipif(not (rust.native_engine() and os.path.exists(tb.TABLE_PATH)), reason='needs the native engine: ' + rust.BUILD)
needs_six = pytest.mark.skipif(not rust.six_pieces(), reason='needs the 6-piece table: python -m makhos.engine.tablebase6')


@native
@needs_six
def test_proofs_agree_with_the_6_piece_table():
    engine = rust.RustEngine(six=False, memory=64)  # it only knows 5 pieces and has to find out the rest
    boards = np.array(list(random_boards(np.random.default_rng(8), 300, (6, 6))))
    answered = 0
    for board, true in zip(boards, results(boards)):
        wins, loses = engine.prove(board, True, 100)[0], engine.prove(board, False, 100)[0]
        answered += (wins != 0) + (loses != 0)
        assert wins in (0, 1 if true == 1 else -1) and loses in (0, 1 if true == -1 else -1), board
    engine.close()
    assert answered > 550


@native
@needs_six
def test_the_winning_move_wins():
    engine, checked = rust.RustEngine(memory=64), 0
    for board in random_boards(np.random.default_rng(9), 60, (7, 8)):
        if engine.prove(board, True, 100)[0] == 1:
            after = engine.proving_move(board, True)
            if after is not None and np.count_nonzero(after) > 6:
                assert engine.prove(after, False, 100)[0] == 1
                checked += 1
    engine.close()
    assert checked > 5
