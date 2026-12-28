"""
The AI's moves, computed one at a time in a separate process.

The compiled search holds Python's global lock, so inside the web server it would freeze every other visitor.
Waiting searches are served in the order they came. A game has at most one, so nobody can push ahead.
"""
import asyncio
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
from multiprocessing import get_context, parent_process
from threading import Thread
from makhos.paths import MODELS

MAX_WAITING = 20  # searches running or waiting, for everyone together
MAX_WAITING_PER_ADDRESS = 5
MODEL_DIR = MODELS

_engine = None  # in the search process only


class Busy(Exception):
    """Too many searches are waiting."""


class Crashed(Exception):
    """The search process died; the next search starts a new one."""


class Searcher:
    """Lives in the web server and passes work to the search process."""
    def __init__(self):
        self.waiting = Counter()  # address -> searches
        self.pool = self._new_pool()

    @staticmethod
    def _new_pool():
        return ProcessPoolExecutor(1, mp_context=get_context('spawn'), initializer=_start)

    async def warm_up(self):
        """Load and compile everything before the first visitor. False if the play styles are unavailable."""
        return await asyncio.get_running_loop().run_in_executor(self.pool, _styles_ready)

    async def run(self, address, function, *args):
        if self.waiting.total() >= MAX_WAITING or self.waiting[address] >= MAX_WAITING_PER_ADDRESS:
            raise Busy
        self.waiting[address] += 1
        pool = self.pool
        try:
            return await asyncio.get_running_loop().run_in_executor(pool, function, *args)
        except BrokenProcessPool as e:
            if self.pool is pool:
                self.pool = self._new_pool()
            raise Crashed from e
        finally:
            self.waiting[address] -= 1
            if not self.waiting[address]:
                del self.waiting[address]

    def close(self):
        self.pool.shutdown(cancel_futures=True)


# Everything below runs in the search process.

def _start():
    global _engine
    Thread(target=_exit_with_parent, daemon=True).start()
    import torch
    from makhos.engine import tablebase
    from makhos.engine.alphabeta import AlphaBeta
    from makhos.engine.rules import MakhosState
    from makhos.play.styles import choose
    torch.set_num_threads(1)
    if not os.path.exists(tablebase.TABLE_PATH):
        print("No endgame table: play styles are off. Build it with python -m makhos.engine.tablebase")
        return
    _engine = AlphaBeta()
    choose(MakhosState(), 'annoying', _engine, nodes=1000)


def _exit_with_parent():
    parent_process().join()
    os._exit(1)


def _styles_ready():
    return _engine is not None


@lru_cache(maxsize=4)
def _model(name):
    # On the CPU, so that it never competes with training for the GPU
    from makhos.neural.loader import load_model
    return load_model(os.path.join(MODEL_DIR, name), device='cpu')


def style_move(state, style, nodes, model_name, past=None, shown=None):
    """(move, summary, what this visitor has been shown with this move in it). model_name is the network that tells Explorer and Risky what is usual."""
    from makhos.play.board import to_vector
    from makhos.play.styles import choose, policy_of
    usual = policy_of(_model(model_name)) if style in ('explorer', 'risky') and model_name else None
    decision = choose(state, style, _engine, nodes, usual, past=past, shown=shown)
    if shown:
        shown.note(to_vector(state.board, state.current_player), decision)
    return decision.move, decision.summary(), shown


def network_move(state, model_name, num_simulations, c_puct, temperature):
    """Move of a network with its own search, or of the network alone with one simulation or none."""
    import numpy as np
    import torch
    from makhos.neural.env import MakhosEnv
    from makhos.neural.mcts import MCTS
    model = _model(model_name)
    env = MakhosEnv()
    env.state = state
    legal = env.get_legal_action_mask()
    if num_simulations <= 1:
        with torch.no_grad():
            logits, _ = model(torch.tensor(env._get_perspective_board(), dtype=torch.float32).unsqueeze(0))
        scores = torch.softmax(logits, dim=-1).squeeze(0).numpy()
    else:
        mcts = MCTS(env, model, num_simulations=num_simulations, c_puct=c_puct, temperature=temperature)
        scores = mcts.get_action_prob(env)
    action = int(np.where(legal, scores, -1).argmax())
    # MakhosEnv plays the first path with this source and target; do the same
    for move in state.get_legal_moves():
        if _action(env, move) == action:
            return move


def _action(env, move):
    """Number of a move as in MakhosEnv.get_legal_action_mask()."""
    (r1, c1), (r2, c2) = move[0], move[-1]
    action = env.coord_to_idx(r1, c1) * 32 + env.coord_to_idx(r2, c2)
    return action if env.state.current_player == 1 else (31 - action // 32) * 32 + 31 - action % 32
