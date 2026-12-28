"""
Focused training data for the middle game and the endgame.

Endgame: exact labels sampled from the tablebase (makhos/engine/tablebase.py).
Middle game: a book of boards that occur often, used as self-play starting positions.
"""
import collections
import os
import pickle
import random

import numba as nb
import numpy as np
import torch

from makhos.paths import DATA
from makhos.engine import tablebase as tb
from makhos.engine.rules import MakhosState, P1
from makhos.neural.env import MakhosEnv

BOOK_PATH = os.path.join(DATA, 'midgame_book.pkl')
MIDGAME_PIECES = (8, 13)
HOLDOUT = 50  # one tablebase position in 50 is never trained on, only used to measure accuracy


# ---------- Endgame ----------

@nb.njit(cache=True)
def _best_actions(table, board, value, out, acts, policy, keeps):
    """Fill policy with the best moves and keeps with every move preserving the result."""
    n = tb.generate(board, out, acts)
    policy[:] = 0
    keeps[:] = 0
    for i in range(n):
        v = tb.child_value(table, out[i])
        if value > 0:
            same, best = v < 0, v < 0 and -v == value
        elif value == 0:
            same = best = v == 0
        else:
            same, best = True, v > 0 and v == -value - 2
        if same:
            keeps[acts[i]] = 1
        if best:
            policy[acts[i]] = 1
    total = policy.sum()
    if total > 0:
        policy /= total
    return n


@nb.njit(cache=True)
def _sample(table, count, holdout, seed):
    np.random.seed(seed)
    boards = np.zeros((count, 32), np.int8)
    policies = np.zeros((count, 1024), np.float32)
    keeps = np.zeros((count, 1024), np.uint8)
    values = np.zeros(count, np.float32)
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    i = 0
    while i < count:
        # 5% two-piece, 25% three-piece, the rest with more; equal wins, draws and losses
        u = np.random.random()
        n = 2 if u < 0.05 else 3 if u < 0.30 else np.random.randint(4, tb.MAX_PIECES + 1)
        idx = np.random.randint(tb.OFFSETS[n], tb.OFFSETS[n + 1])
        if (idx % HOLDOUT == 0) != holdout:
            continue
        v = table[idx]
        # skip impossible and already finished positions
        if v == tb.INVALID or v == -1 or np.sign(v) != i % 3 - 1:
            continue
        tb.decode(idx, boards[i])
        _best_actions(table, boards[i], v, out, acts, policies[i], keeps[i])
        values[i] = np.sign(v)
        i += 1
    return boards, policies, values, keeps


def sample_endgames(table, count, holdout=False, seed=None):
    seed = random.randrange(2 ** 31) if seed is None else seed
    return _sample(np.asarray(table), count, holdout, seed)


def endgame_accuracy(model, table, count=6000, seed=0):
    """Accuracy of the bare network, without search, on tablebase positions held out of training."""
    boards, _, values, keeps = sample_endgames(table, count, holdout=True, seed=seed)
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits, pred = model(torch.from_numpy(boards).to(device))
    logits, pred = logits.cpu().numpy(), pred.cpu().numpy()[:, 0]
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    good = np.zeros(count, bool)
    for i in range(count):
        legal = acts[:tb.generate(boards[i], out, acts)]
        good[i] = keeps[i, legal[np.argmax(logits[i, legal])]]
    live = values >= 0  # in lost positions every move keeps the result
    outcome = np.where(pred > 1 / 3, 1, np.where(pred < -1 / 3, -1, 0))
    return {'result_accuracy': float(np.mean(outcome == values)),
            'move_accuracy': float(np.mean(good[live]))}


# ---------- Middle game ----------

@nb.njit(cache=True)
def _legal_batch(boards, mask):
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    mask[:] = False
    for g in range(len(boards)):
        for i in range(tb.generate(boards[g], out, acts)):
            mask[g, acts[i]] = True


@nb.njit(cache=True)
def _apply_batch(boards, actions):
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    for g in range(len(boards)):
        for i in range(tb.generate(boards[g], out, acts)):
            if acts[i] == actions[g]:
                boards[g] = -out[i][::-1]
                break


def build_midgame_book(model, games=100000, batch=4000, plies=50, min_count=3, temperature=0.5, path=BOOK_PATH):
    """
    Play fast network-only games and count the middle-game boards that come up.
    Master games are counted too when data/games_of_people is present.
    """
    device = next(model.parameters()).device
    model.eval()
    counts = collections.Counter()
    start = MakhosEnv()._get_perspective_board()
    for _ in range(games // batch):
        boards = np.repeat(start[None], batch, axis=0)
        for _ in range(plies):
            mask = np.zeros((len(boards), 1024), dtype=np.bool_)
            _legal_batch(boards, mask)
            alive = mask.any(axis=1)
            boards, mask = boards[alive], mask[alive]
            if not len(boards):
                break
            with torch.no_grad():
                logits, _ = model(torch.from_numpy(boards).to(device))
                logits[~torch.from_numpy(mask).to(device)] = -float('inf')
                actions = torch.multinomial(torch.softmax(logits / temperature, 1), 1)[:, 0].cpu().numpy()
            _apply_batch(boards, actions)
            _count(counts, boards)
    _count_master_games(counts)
    book = {k: v for k, v in counts.items() if v >= min_count}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(book, f)
    print(f"Middle-game book: {len(book):,} boards seen at least {min_count} times "
          f"(of {len(counts):,} distinct)")
    return book


def _count(counts, boards):
    """Count middle-game boards where neither side is more than one piece ahead."""
    total = np.count_nonzero(boards, axis=1)
    balance = np.abs((boards > 0).sum(1) - (boards < 0).sum(1))
    for b in boards[(total >= MIDGAME_PIECES[0]) & (total <= MIDGAME_PIECES[1]) & (balance <= 1)]:
        counts[b.tobytes()] += 1


def _count_master_games(counts):
    from makhos.neural.pgn_parser import get_1024_action, parse_database, square_to_coord
    for game in parse_database():
        env = MakhosEnv()
        for token in game["tokens"]:
            squares = token.replace('x', '-').split('-')
            _, path = get_1024_action(env.state.get_legal_moves(),
                                      square_to_coord(squares[0]), square_to_coord(squares[-1]))
            if path is None:
                break
            env.state.make_move(path)
            _count(counts, env._get_perspective_board()[None])


def load_midgame_book(path=BOOK_PATH):
    with open(path, 'rb') as f:
        return pickle.load(f)


def env_from_board(vec):
    """Environment with player 1 to move on the given perspective board."""
    env = MakhosEnv()
    board = [[0] * 8 for _ in range(8)]
    for i, p in enumerate(vec):
        r, c = env.idx_to_coord(i)
        board[r][c] = int(p)
    env.state = MakhosState(board, P1)
    return env


def sample_midgame_envs(book, count):
    """
    Starting positions: pick a piece count evenly, then a board in proportion to its frequency.
    Without the even split nearly every start would be an early 12-13 piece board.
    """
    groups = collections.defaultdict(list)
    for key, freq in book.items():
        groups[int(np.count_nonzero(np.frombuffer(key, np.int8)))].append((key, freq))
    keys = []
    for size in random.choices(list(groups), k=count):
        boards, weights = zip(*groups[size])
        keys.append(random.choices(boards, weights=weights)[0])
    return [env_from_board(np.frombuffer(k, np.int8)) for k in keys]
