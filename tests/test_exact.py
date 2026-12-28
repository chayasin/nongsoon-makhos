import numpy as np
import pytest

from makhos.engine import tablebase as tb
from makhos.engine import tablebase6 as t6
from makhos.learn.exact import results


def test_results_from_the_files(tmp_path, monkeypatch):
    """Files with made-up values: every board must get the one that stands at its place."""
    rng, boards = np.random.default_rng(1), []
    while len(boards) < 60:
        b = np.zeros(32, np.int8)
        b[rng.choice(np.arange(4, 28), 6, replace=False)] = [1, 1, 2, -1, -1, -2] if len(boards) % 2 else [1, 1, 1, 2, -2, -2]
        boards.append(b)
    boards = np.array(boards)
    for kind in ((2, 1, 2, 1), (3, 1, 0, 2)):
        np.save(t6.file_of(str(tmp_path), kind), (np.arange(t6.class_size(*kind)) % 3 - 1).astype(np.int8))
    five = boards[0].copy()
    five[np.flatnonzero(five)[0]] = 0
    alone = np.zeros(32, np.int8)
    alone[8:14] = 1
    said = results(np.stack([*boards, five, alone, -alone]), str(tmp_path))
    assert list(said[:60]) == [t6.locate(b, False) % 3 - 1 for b in boards]
    assert list(said[60:]) == [9, 1, -1]


def test_an_impossible_position_is_an_error(tmp_path):
    np.save(t6.file_of(str(tmp_path), (0, 1, 0, 5)), np.full(t6.class_size(0, 1, 0, 5), 127, np.int8))
    b = np.zeros(32, np.int8)
    b[:6] = [2, -2, -2, -2, -2, -2]
    with pytest.raises(ValueError):
        results(b[None], str(tmp_path))
