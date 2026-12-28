"""
Does Trickster in the browser decide exactly like Trickster in Python? Same integers, same endgame table, no chance involved.

    python engine/style_check.py [nodes] [games]      needs node, data/tablebase_5.npy and data/small_table_5_step2.bin
"""
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
from check import evaluate  # noqa: E402  (also puts the integers into the Python search)
from makhos.engine.alphabeta import AlphaBeta  # noqa: E402
from makhos.engine.rules import MakhosState  # noqa: E402
from makhos.play import cool  # noqa: E402

cool.evaluate = evaluate
from makhos.play.board import to_vector  # noqa: E402
from makhos.play.styles import choose, get_style  # noqa: E402

NAMES = {'only move': 'only'}
BROWSER = get_style('trickster', chance=False)  # the Rust version always plays the biggest trick


class First:
    """Instead of chance: always the first choice"""
    choice = staticmethod(lambda x: x[0])
    shuffle = staticmethod(lambda x: None)


def answers(job):
    seed, nodes, games = job
    rng, engine, found = np.random.default_rng(seed), AlphaBeta(), []
    for g in range(games):
        state, past, quiet = MakhosState(), [], 0
        if g % 3 == 0:  # endgames: exact play, traps, detours
            board = [[0] * 8 for _ in range(8)]
            dark = [(r, c) for r in range(1, 7) for c in range(8) if (r + c) % 2]
            for i, k in enumerate(rng.permutation(len(dark))[:rng.integers(4, 9)]):
                board[dark[k][0]][dark[k][1]] = (1 if i % 2 else -1) * (2 if rng.random() < 0.3 else 1)
            state = MakhosState(board)
        for ply in range(70):
            legal = state.get_legal_moves()
            if state.is_game_over()[0]:
                break
            before = to_vector(state.board, state.current_player)
            move = legal[rng.integers(len(legal))]
            if len(legal) > 1 and rng.random() < (0.5 if g % 3 == 0 else 0.3):
                d = choose(state, BROWSER, engine, nodes, rng=First)
                found.append(dict(board=before.tolist(), past=[b.tolist() for b in past], quiet=quiet, reason=NAMES.get(d.reason, d.reason),
                                  after=to_vector(d.state.board, state.current_player).tolist(), score=int(d.score), depth=d.depth, drop=int(d.drop)))
                if rng.random() < 0.7:
                    move = d.move
            state.make_move(move)
            quiet = state.moves_without_capture
            past = past + [before] if quiet else []
    return found


if __name__ == '__main__':
    nodes, games = int(sys.argv[1]) if len(sys.argv) > 1 else 5000, int(sys.argv[2]) if len(sys.argv) > 2 else 6
    with ProcessPoolExecutor(4) as pool:
        cases = sum(pool.map(answers, [(s, nodes, games) for s in range(4)]), [])
    print(len(cases), 'decisions:', dict(Counter(c['reason'] for c in cases)))
    with tempfile.NamedTemporaryFile('w', suffix='.json') as f:
        json.dump(dict(nodes=nodes, cases=cases), f)
        f.flush()
        sys.exit(subprocess.run(['node', os.path.join(HERE, 'style_check.mjs'), f.name]).returncode)
