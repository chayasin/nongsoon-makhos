"""
Batched PUCT search for Makhos.

Many positions are searched in lockstep: the trees and the rules run in numba on the CPU and
all waiting leaves go to the network in one batch. The search formula, the visit counting and
the draw rules are those of makhos/neural/mcts.py and makhos/engine/rules.py.

Boards are 32-vectors from the side to move and actions are source * 32 + target, as in MakhosEnv.

Two extra facts about a position matter to the engine and can be passed in:
    clocks   MakhosState.moves_without_capture (draw at 50)
    hist     hist[g, c] is the key of the position when the clock was c; used for threefold repetition
    players  1 or -1. Two capture routes can share source and target. MakhosEnv then plays the first
             one in its own scan order, which is mirrored for player 2.
Numba thread count: numba.set_num_threads (default here: THREADS).
"""
import glob
import os
from collections import namedtuple

import numba as nb
import numpy as np
import torch

from makhos.engine import tablebase as tb

DRAW_PLIES = 50
# True reproduces an old engine bug where long king slides reset the draw clock and repetition history.
LONG_SLIDE_RESETS = False
THREADS = 3
nb.set_num_threads(min(THREADS, nb.config.NUMBA_NUM_THREADS))

ZOBRIST = np.random.default_rng(20240501).integers(1, 2 ** 63, (32, 5)).astype(np.uint64)
NO_TABLE = np.zeros(0, np.int8)
NO_TABLE.flags.writeable = False  # same numba type as the memory-mapped table

WAITING, OPEN, FIXED = 0, 1, 2  # node needs the network / has children / has a known value

Tree = namedtuple('Tree', [
    'board', 'key', 'clock', 'kind', 'value', 'first', 'count', 'visits',  # per node
    'act', 'prior', 'edge_visits', 'edge_sum', 'child',                    # per edge
    'nodes', 'edges', 'sims', 'depth', 'path_node', 'path_edge'])          # per game


def _drop_stale_cache():
    """
    numba only notices changes in the file that holds a cached function, not in the functions it
    calls. Discard our compiled code when makhos/engine/tablebase.py is newer. For the same reason all
    compiled code of fast_selfplay.py lives here.
    """
    changed = os.path.getmtime(tb.__file__)
    for path in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), '__pycache__', 'fast_search.*.nbi')):
        try:
            if os.path.getmtime(path) < changed:
                os.remove(path)
        except OSError:  # another process got there first
            pass


_drop_stale_cache()


# ---------- Rules ----------

@nb.njit(cache=True)
def _key(board):
    key = np.uint64(0)
    for i in range(32):
        if board[i] != 0:
            key ^= ZOBRIST[i, board[i] + 2]
    return key


@nb.njit(cache=True)
def _play(board, action, player, clock, out, acts, child):
    """Write the opponent's view after action into child. Returns the new clock, -1 if illegal."""
    n = tb.generate(board, out, acts)
    chosen = -1
    for i in range(n):
        if acts[i] == action:
            chosen = i
            if player == 1:
                break
    if chosen < 0:
        return -1
    before, after = 0, 0
    for i in range(32):
        before += board[i] != 0
        after += out[chosen, i] != 0
        child[31 - i] = -out[chosen, i]
    if after < before or board[action // 32] == 1:
        return 0
    if LONG_SLIDE_RESETS and abs(action // 128 - action % 32 // 4) >= 2:  # rows moved
        return 0
    return clock + 1


@nb.njit(cache=True)
def _drawn(line, clock):
    """50-ply rule, or third occurrence of line[clock]."""
    if clock >= DRAW_PLIES:
        return True
    seen = 1
    for c in range(clock - 2, -1, -2):
        seen += line[c] == line[clock]
    return seen >= 3


@nb.njit(cache=True)
def _probe(table, board):
    """Raw tablebase entry, or INVALID when the table does not cover the board."""
    pieces = 0
    for i in range(32):
        pieces += board[i] != 0
    if len(table) == 0 or pieces < 2 or pieces > tb.MAX_PIECES or not tb.is_legal_position(board):
        return tb.INVALID
    return int(table[tb.index_of(board, False)])


@nb.njit(cache=True)
def _unique_actions(board, out, acts):
    """Sorted distinct legal actions at the front of acts; returns their count."""
    n = tb.generate(board, out, acts)
    acts[:n].sort()
    m = 0
    for i in range(n):
        if m == 0 or acts[i] != acts[m - 1]:
            acts[m] = acts[i]
            m += 1
    return m


@nb.njit(cache=True)
def _outcome(board, line, clock, out, acts):
    """(finished, result for the side to move), in the order used by MakhosState.is_game_over."""
    if _drawn(line, clock):
        return True, 0
    mine, theirs = 0, 0
    for i in range(32):
        mine += board[i] > 0
        theirs += board[i] < 0
    if mine == 0:
        return True, -1
    if theirs == 0:
        return True, 1
    if tb.generate(board, out, acts) == 0:
        return True, -1
    return False, 0


# ---------- Played games (used by fast_selfplay.py) ----------

@nb.njit(cache=True)
def _judge(boards, clocks, hist, table, finished, result):
    """Set finished, and result for the side to move, of every game."""
    out, acts = np.empty((tb.MAX_MOVES, 32), np.int8), np.empty(tb.MAX_MOVES, np.int64)
    for g in range(len(boards)):
        over, value = _outcome(boards[g], hist[g], clocks[g], out, acts)
        if not over:
            v = _probe(table, boards[g])
            if v != tb.INVALID:
                over, value = True, np.sign(v)
        finished[g], result[g] = over, value


@nb.njit(cache=True)
def _step(boards, players, clocks, hist, actions):
    """Play one action in every game, in place. Returns False if an action was illegal."""
    out, acts = np.empty((tb.MAX_MOVES, 32), np.int8), np.empty(tb.MAX_MOVES, np.int64)
    child = np.empty(32, np.int8)
    for g in range(len(boards)):
        clock = _play(boards[g], actions[g], players[g], clocks[g], out, acts, child)
        if clock < 0:
            return False
        boards[g], clocks[g], players[g] = child, clock, -players[g]
        hist[g, clock] = _key(child)
    return True


@nb.njit(cache=True)
def _forced(boards, actions):
    """actions[g] is the only legal action, or -1 when there is a choice."""
    out, acts = np.empty((tb.MAX_MOVES, 32), np.int8), np.empty(tb.MAX_MOVES, np.int64)
    for g in range(len(boards)):
        actions[g] = acts[0] if _unique_actions(boards[g], out, acts) == 1 else -1


# ---------- Tree ----------

@nb.njit(cache=True)
def _new_node(tree, g, board, clock, line, table, out, acts):
    node = tree.nodes[g]
    tree.nodes[g] += 1
    tree.board[g, node] = board
    tree.clock[g, node] = clock
    line[clock] = _key(board)
    tree.key[g, node] = line[clock]
    tree.visits[g, node] = 0
    tree.count[g, node] = 0
    tree.kind[g, node] = FIXED
    tree.value[g, node] = 0.0
    if node > 0 and not _drawn(line, clock):
        v = _probe(table, board)
        if v != tb.INVALID:
            tree.value[g, node] = np.sign(v)
            return node
    over, result = _outcome(board, line, clock, out, acts)
    if over:
        tree.value[g, node] = result
        return node
    n, e = _unique_actions(board, out, acts), tree.edges[g]
    tree.kind[g, node] = WAITING
    tree.first[g, node], tree.count[g, node] = e, n
    for i in range(n):
        tree.act[g, e + i] = acts[i]
        tree.edge_visits[g, e + i] = 0
        tree.edge_sum[g, e + i] = 0.0
        tree.child[g, e + i] = -1
    tree.edges[g] += n
    return node


@nb.njit(cache=True)
def _backup(tree, g, value):
    """value is for the side to move at the leaf; edge sums are for the side choosing the edge."""
    d = tree.depth[g]
    tree.visits[g, tree.path_node[g, d]] += 1
    for i in range(d - 1, -1, -1):
        value = -value
        tree.visits[g, tree.path_node[g, i]] += 1
        tree.edge_visits[g, tree.path_edge[g, i]] += 1
        tree.edge_sum[g, tree.path_edge[g, i]] += value
    tree.sims[g] += 1


# numba drops writes to namedtuple fields made directly inside a prange body (seen with 0.68.1),
# so each parallel loop below only calls a serial function that does the work for one game.

@nb.njit(cache=True)
def _plant_one(tree, g, board, clock, past, table):
    out, acts = np.empty((tb.MAX_MOVES, 32), np.int8), np.empty(tb.MAX_MOVES, np.int64)
    _new_node(tree, g, board, clock, past.copy(), table, out, acts)
    tree.path_node[g, 0] = 0


@nb.njit(cache=True, parallel=True)
def _plant(tree, boards, clocks, hist, table):
    for g in nb.prange(len(boards)):
        _plant_one(tree, g, boards[g], clocks[g], hist[g], table)


@nb.njit(cache=True)
def _walk(tree, g, player, past, sims, c_puct, table):
    """Simulate in one tree until a leaf needs the network (True) or the simulations are used (False)."""
    if tree.kind[g, 0] == FIXED:
        return False
    out, acts = np.empty((tb.MAX_MOVES, 32), np.int8), np.empty(tb.MAX_MOVES, np.int64)
    line, board = np.empty(DRAW_PLIES + 1, np.uint64), np.empty(32, np.int8)
    room = tree.act.shape[1] - tb.MAX_MOVES
    while tree.sims[g] < sims and tree.edges[g] <= room:
        line[:] = past
        node, d = 0, 0
        while tree.kind[g, node] == OPEN:
            scale = c_puct * np.sqrt(tree.visits[g, node])
            best, best_e = -np.inf, -1
            for e in range(tree.first[g, node], tree.first[g, node] + tree.count[g, node]):
                n = tree.edge_visits[g, e]
                u = scale * tree.prior[g, e] / (1 + n)
                if n:
                    u += tree.edge_sum[g, e] / n
                if u > best:
                    best, best_e = u, e
            child = tree.child[g, best_e]
            if child < 0:
                clock = _play(tree.board[g, node], tree.act[g, best_e], player if d % 2 == 0 else -player,
                              tree.clock[g, node], out, acts, board)
                child = _new_node(tree, g, board, clock, line, table, out, acts)
                tree.child[g, best_e] = child
            tree.path_edge[g, d] = best_e
            d += 1
            tree.path_node[g, d] = child
            node = child
            line[tree.clock[g, node]] = tree.key[g, node]
        tree.depth[g] = d
        if tree.kind[g, node] == WAITING:
            return True
        _backup(tree, g, tree.value[g, node])
    return False


@nb.njit(cache=True, parallel=True)
def _select(tree, players, hist, sims, c_puct, table, waiting):
    for g in nb.prange(len(players)):
        waiting[g] = _walk(tree, g, players[g], hist[g], sims, c_puct, table)


@nb.njit(cache=True)
def _expand_one(tree, g, logits, value):
    """Give the waiting leaf its priors and back up the network value."""
    node = tree.path_node[g, tree.depth[g]]
    lo = tree.first[g, node]
    hi = lo + tree.count[g, node]
    top = -np.inf
    for e in range(lo, hi):
        top = max(top, logits[tree.act[g, e]])
    total = 0.0
    for e in range(lo, hi):
        tree.prior[g, e] = np.exp(logits[tree.act[g, e]] - top)
        total += tree.prior[g, e]
    for e in range(lo, hi):
        tree.prior[g, e] /= total
    tree.kind[g, node] = OPEN
    _backup(tree, g, value)


@nb.njit(cache=True, parallel=True)
def _expand(tree, games, logits, values):
    for i in nb.prange(len(games)):
        _expand_one(tree, games[i], logits[i], values[i])


@nb.njit(cache=True)
def _collect(tree, visits, values):
    for g in range(len(visits)):
        for e in range(tree.count[g, 0]):
            if tree.edge_visits[g, e]:
                visits[g, tree.act[g, e]] = tree.edge_visits[g, e]
                values[g, tree.act[g, e]] = tree.edge_sum[g, e] / tree.edge_visits[g, e]


def _allocate(games, sims):
    n, e = sims + 1, sims * 16 + 2 * tb.MAX_MOVES
    node = lambda t, *s: np.empty((games, n) + s, t)
    edge = lambda t: np.empty((games, e), t)
    return Tree(node(np.int8, 32), node(np.uint64), node(np.int64), node(np.int8), node(np.float64),
                node(np.int64), node(np.int64), node(np.int64),
                edge(np.int64), edge(np.float64), edge(np.int64), edge(np.float64), edge(np.int64),
                np.zeros(games, np.int64), np.zeros(games, np.int64), np.zeros(games, np.int64),
                np.zeros(games, np.int64), node(np.int64), node(np.int64))


def _grow(tree):
    """Double the edge storage; only positions with many kings need it."""
    return tree._replace(**{k: np.concatenate([getattr(tree, k), np.empty_like(getattr(tree, k))], axis=1)
                            for k in ('act', 'prior', 'edge_visits', 'edge_sum', 'child')})


# ---------- Public ----------

def network_evaluator(model, device=None):
    """evaluate(boards) for any network taking (B, 32) and returning (policy logits, values)."""
    device = next(model.parameters()).device if device is None else torch.device(device)
    model.to(device).eval()

    def evaluate(boards):
        with torch.inference_mode():
            logits, values = model(torch.from_numpy(boards).to(device).float())
            return logits.float().cpu().numpy(), values.float().cpu().numpy()
    return evaluate


def fresh_history(boards):
    """Clocks and history for positions with no known past."""
    hist = np.zeros((len(boards), DRAW_PLIES + 1), np.uint64)
    hist[:, 0] = [_key(b) for b in boards]
    return np.zeros(len(boards), np.int64), hist


def search(evaluate, boards, sims, c_puct=1.5, noise=0.0, alpha=0.3, table=None,
           players=None, clocks=None, hist=None, rng=None):
    """
    Search every board with `sims` simulations. As in makhos/neural/mcts.py the first one expands the root,
    so root visits add up to sims - 1.

    Args:
        evaluate: boards (n, 32) int8 -> policy logits (n, 1024), values (n,) or (n, 1), as numpy arrays.
        noise: share of Dirichlet(alpha) noise in the root priors (self-play uses 0.25).
        table: tablebase from makhos.engine.tablebase.load(); gives exact values below the root.
        players, clocks, hist: see the module notes. Default: player 1, no past.
    Returns:
        visits (B, 1024) int32 and mean values (B, 1024) float32 for the side to move at the root.
        Unvisited actions have value 0; finished positions have no visits.
    """
    boards = np.ascontiguousarray(boards, np.int8)
    games = len(boards)
    players = np.ones(games, np.int64) if players is None else np.ascontiguousarray(players, np.int64)
    if (clocks is None) != (hist is None):
        raise ValueError("pass clocks and hist together")
    if clocks is None:
        clocks, hist = fresh_history(boards)
    clocks, hist = np.ascontiguousarray(clocks, np.int64), np.ascontiguousarray(hist, np.uint64)
    table = NO_TABLE if table is None else np.asarray(table)
    rng = np.random.default_rng() if rng is None else rng

    tree = _allocate(games, sims)
    waiting = np.zeros(games, np.bool_)
    _plant(tree, boards, clocks, hist, table)
    first = True
    while True:
        _select(tree, players, hist, sims, c_puct, table, waiting)
        todo = np.flatnonzero(waiting)
        if len(todo):
            leaves = tree.path_node[todo, tree.depth[todo]]
            logits, values = evaluate(tree.board[todo, leaves])
            _expand(tree, todo, np.ascontiguousarray(logits, np.float32),
                    np.ascontiguousarray(values, np.float32).reshape(-1))
        if first and noise > 0:
            for g in todo:
                n = tree.count[g, 0]
                tree.prior[g, :n] = (1 - noise) * tree.prior[g, :n] + noise * rng.dirichlet(np.full(n, alpha))
        first = False
        if tree.edges.max(initial=0) > tree.act.shape[1] - tb.MAX_MOVES:
            tree = _grow(tree)
        elif not len(todo):
            break
    visits, means = np.zeros((games, 1024), np.int32), np.zeros((games, 1024), np.float32)
    _collect(tree, visits, means)
    return visits, means
