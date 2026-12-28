import shutil

import numpy as np
import pytest

from makhos.engine.alphabeta import BEST_NET
from makhos.engine.rust import native_engine
from makhos.learn.fast import data


@pytest.mark.skipif(not (native_engine() and shutil.which('node')), reason='needs node and the native engine')
@pytest.mark.parametrize('starts', [False, True])
def test_the_program_plays_the_same_games_as_node(tmp_path, starts):
    file = None
    if starts:
        board = np.array([-1] * 8 + [0] * 16 + [1] * 8, np.int8)
        file = tmp_path / 'starts.npz'
        np.savez(file, boards=np.array([board, np.where(np.arange(32) == 27, 0, board)], np.int8))
        file = str(file)
    found = []
    for node in (True, False):
        out = tmp_path / str(node)
        games, positions = data(BEST_NET, 300, 1, 0.05, starts=file, out=str(out), seed=5, native=True, node=node)
        saved = np.load(next(out.glob('*.npz')))
        assert games > 3 and positions == len(saved['boards'])
        found.append(saved)
    n = min(len(x['boards']) for x in found)  # one of them may have had time for more games
    for name in ('boards', 'scores', 'results', 'games', 'place', 'move', 'depth', 'nodes'):
        assert (found[0][name][:n] == found[1][name][:n]).all()
