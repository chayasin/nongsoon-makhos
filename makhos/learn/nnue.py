"""
Train and test the small network used by makhos/engine/alphabeta.py.

    python -m makhos.learn.nnue data --minutes 10     CPU: engine games, saved to data/nnue/
    python -m makhos.learn.nnue fit                   GPU: writes data/nnue_net.npz
    python -m makhos.learn.nnue match --pairs 200     network against the table or --against FILE, at equal time
"""
import argparse
import concurrent.futures
import glob
import math
import os
import time

import numba as nb
import numpy as np

from makhos.paths import DATA, GAMES
from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import BEST_NET, PHASES, AlphaBeta, DECIDED, _search, empty_net, evaluate_table, hash_board, load_net

NET = os.path.join(DATA, 'nnue_net.npz')
NO_RESULT = 9  # in `results`: a position that was not played to an end. The score alone is its target
SCALE = 45.0  # win chance = sigmoid(score / SCALE); keep at the value net_v1 and net_v2 were trained with


@nb.njit
def _start(board, plies, outs, acts):
    """Random opening. Returns False if the game ended on the way."""
    board[:] = 0
    board[:8] = -1
    board[24:] = 1
    for _ in range(plies):
        n = tb.generate(board, outs[0], acts[0])
        if n == 0:
            return False
        board[:] = -outs[0, np.random.randint(n)][::-1]
    return True


@nb.njit
def _game(nodes, blunder, table, weights, nets, outs, acts, tts, board, rec_board, rec_score, rec_ply, seen):
    """
    Play from board. Side to move at the start uses engine 0, the other engine 1.
    Returns (records, plies, result for the starting side, or 9 if unfinished).
    """
    n_rec, clock = 0, 0
    for ply in range(200):
        sign = 1 if ply % 2 == 0 else -1
        pieces, mine = 0, 0
        for i in range(32):
            pieces += board[i] != 0
            mine += board[i] > 0
        if mine == 0:
            return n_rec, ply, -sign
        if pieces <= tb.MAX_PIECES:
            v = table[tb.index_of(board, False)]
            return n_rec, ply, sign * (1 if v > 0 else -1 if v < 0 else 0)
        key = hash_board(board)
        repeats = 0
        for i in range(ply - 2, -1, -2):
            repeats += seen[i] == key
        if repeats >= 2 or clock >= 50:
            return n_rec, ply, 0
        seen[ply] = key
        n = tb.generate(board, outs[0], acts[0])
        if n == 0:
            return n_rec, ply, -sign
        kids = outs[0, :n].copy()
        kid_acts = acts[0, :n].copy()
        side = ply % 2
        pick = 0
        if n > 1:
            tt_key, tt_val = tts[side]
            action, score, depth, _ = _search(table, board, 60, nodes[side], seen[:ply].copy(), outs, acts,
                                              tt_key, tt_val, np.zeros(1024, np.int64), weights, nets[side])
            left = 0
            for i in range(32):
                left += kids[0, i] != 0
            if left == pieces and depth > 0:  # quiet positions only
                rec_board[n_rec] = board
                rec_score[n_rec] = max(-DECIDED, min(DECIDED, score))
                rec_ply[n_rec] = ply
                n_rec += 1
            if np.random.random() < blunder:
                pick = np.random.randint(n)
            else:
                while kid_acts[pick] != action:
                    pick += 1
        kid, clock = kids[pick], clock + 1
        for i in range(32):
            if (board[i] == 1 and kid[i] == 0) or (board[i] < 0 and kid[i] == 0):
                clock = 0
        board[:] = -kid[::-1]
    return n_rec, 200, 9


@nb.njit
def _seed(s):
    np.random.seed(s)


class Player:
    """Buffers for playing compiled games between two networks."""

    def __init__(self, net_a=None, net_b=None, bits=18):
        a, b = (AlphaBeta(net=n or empty_net()) for n in (net_a, net_b))
        self.table, self.weights, self.outs, self.acts = a.table, a.weights, a.outs, a.acts
        self.nets = (a.net, b.net)
        self.tts = tuple((np.zeros(1 << bits, np.int64), np.zeros((1 << bits, 4), np.int64)) for _ in range(2))
        self.boards, self.scores = np.zeros((200, 32), np.int8), np.zeros(200, np.int64)
        self.plies, self.seen = np.zeros(200, np.int64), np.zeros(200, np.int64)

    def play(self, start, nodes, blunder=0.0, swap=False):
        for key, _ in self.tts:
            key[:] = 0
        nets = self.nets[::-1] if swap else self.nets
        nodes = nodes[::-1] if swap else nodes
        n, _, result = _game(nodes, blunder, self.table, self.weights, nets, self.outs, self.acts, self.tts,
                             start.copy(), self.boards, self.scores, self.plies, self.seen)
        return n, result


def data_worker(job):
    seed, seconds, nodes, use_net, starts = job
    given = np.load(starts)['boards'] if starts else None
    net = load_net(use_net) if use_net else None
    p, rng = Player(net, net, bits=15), np.random.default_rng(seed)
    _seed(seed % 2 ** 31)
    start = np.zeros(32, np.int8)
    boards, scores, results, games, g = [], [], [], [], 0
    end = time.time() + seconds
    while time.time() < end:
        if given is not None:  # openings are covered by the earlier rounds
            start[:] = given[rng.integers(len(given))]
        elif not _start(start, int(rng.integers(2, 11)), p.outs, p.acts):
            continue
        n, result = p.play(start, (nodes, nodes), blunder=0.05)
        if result == 9:
            continue
        boards.append(p.boards[:n].copy())
        scores.append(p.scores[:n].astype(np.int16))
        results.append((result * np.where(p.plies[:n] % 2 == 0, 1, -1)).astype(np.int8))
        games.append(np.full(n, g))
        g += 1
    os.makedirs(GAMES, exist_ok=True)
    np.savez_compressed(os.path.join(GAMES, f'{seed}.npz'), boards=np.concatenate(boards),
                        scores=np.concatenate(scores), results=np.concatenate(results), games=np.concatenate(games))
    return g, sum(map(len, boards))


def device():
    """The graphics card if there is one: NVIDIA, or the one in a Mac."""
    import torch
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def features(boards):
    """16 feature numbers per board; 128 stands for "no piece". In parts: 20 million boards at once needed 16 GB."""
    out = np.empty((len(boards), 16), np.uint8)
    for i in range(0, len(boards), 1 << 18):
        b = boards[i:i + (1 << 18)]
        kinds = np.select([b == 1, b == 2, b == -1, b == -2], [0, 1, 2, 3], -1)
        out[i:i + len(b)] = np.sort(np.where(kinds >= 0, kinds * 32 + np.arange(32), 128), axis=1)[:, :16]
    return out


def fit(hidden=128, epochs=30, blend=0.7, batch=8192, tries=3, teacher=None, trust=0.75, out=None, mix=1.0, experts=1, exact=False):
    """exact: learn the true result of positions with 6 pieces, see exact.py. experts: small output networks, of which each position uses one, see alphabeta.expert_of. blend: share of the search score in the target; the rest is the game result.

    Several random starts are tried, and the best on the games held out is kept.
    teacher: file of a big network (makhos/learn/teacher.py), or two, whose answers make up `trust` of the training target. With
    two, the first counts for `mix` and the second for the rest. The held-out
    measures never use it, so results with and without a teacher can be compared.
    """
    import torch
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(GAMES, '*.npz')))]
    boards, scores, results = (np.concatenate([d[k] for d in parts]) for k in ('boards', 'scores', 'results'))
    held = np.concatenate([d['games'] % 20 == 0 for d in parts])
    weights = AlphaBeta().weights
    base = _table_scores(boards, weights)
    dev = device()
    idx = torch.from_numpy(features(boards)).to(dev)  # one byte each: 8 would fill the card at 50 million positions
    base = torch.from_numpy(base).to(dev)
    group = torch.from_numpy(groups(boards)).to(dev)
    value = torch.sigmoid(torch.from_numpy(scores.astype(np.float32)).to(dev) / SCALE)
    played = torch.from_numpy(results != NO_RESULT).to(dev)
    outcome = torch.where(played, torch.from_numpy((results.astype(np.float32) + 1) / 2).to(dev), value)
    target = blend * value + (1 - blend) * outcome
    train = torch.from_numpy(np.flatnonzero(~held)).to(dev)
    test = torch.from_numpy(np.flatnonzero(held)).to(dev)
    print(f"{len(boards):,} positions ({len(test):,} held out) on {dev}", flush=True)
    lesson = target
    if teacher:
        from makhos.learn.teacher import answers
        files = [teacher] if isinstance(teacher, str) else teacher
        said = answers(files[0], boards, base / SCALE)
        if len(files) > 1:
            said = mix * said + (1 - mix) * answers(files[1], boards, base / SCALE)
        lesson = trust * said + (1 - trust) * target
    if exact:
        from makhos.learn.exact import results as known
        true = torch.from_numpy(known(boards)).to(dev)
        lesson = torch.where(true == 9, lesson, (true + 1) / 2)
        print(f"{(true != 9).sum().item():,} positions with their true result", flush=True)

    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def held_out(logits):
        """Loss against the game results, error against the search, the loss that training lowers, and the error in each phase."""
        with torch.no_grad():
            out = torch.cat([logits(r) for r in test.split(65536)])
        error = (torch.sigmoid(out) - value[test]) ** 2
        phases = [error[group[test] % PHASES == g].mean().item() ** 0.5 for g in range(PHASES)]
        ended = played[test]
        return bce(out[ended], outcome[test][ended]).item(), error.mean().item() ** 0.5, bce(out, target[test]).item(), phases

    def show(name, found, end=''):
        print(f"{name}: outcome loss {found[0]:.4f}, error against search {found[1]:.4f}, target loss {found[2]:.5f}, "
              f"error with up to 7, 9, 12, 16 pieces {' '.join(f'{x:.4f}' for x in found[3])}{end}", flush=True)

    show("table alone", held_out(lambda rows: base[rows] / SCALE))
    w1, c1, w2, c2, w3 = (torch.from_numpy(np.load(BEST_NET)[k]).to(dev) for k in ('w1', 'b1', 'w2', 'b2', 'w3'))
    w1 = torch.cat([w1, torch.zeros_like(w1[:1])])
    in_use = held_out(lambda rows: (base[rows] + 100 * judged(
        torch.relu((w1[idx[rows].long()].sum(1) + c1).clamp(0, 1) @ w2 + c2) * w3, group[rows])) / SCALE)
    show("network in use", in_use)

    best = None
    for seed in range(tries):
        torch.manual_seed(seed)
        found, net = _fit_once(hidden, epochs, batch, train, idx, base, lesson, held_out, lambda *a: show(f"start {seed}", *a), experts, group)
        if best is None or found[2] < best[0][2]:
            best = found, net
            np.savez(out or NET, **net)
    show("kept", best[0])
    w3 = best[1]['w3']
    print(f"output weights: {(w3 > 0).sum()} raise the score, {(w3 < 0).sum()} lower it", flush=True)
    if best[0][2] > in_use[2]:
        print("WARNING: worse than the network in use on the same positions. Find out why before playing matches.", flush=True)


def groups(boards):
    """The expert among 8 of every board, as alphabeta.expert_of; among 4 it is this one without the kings."""
    pieces = np.count_nonzero(boards, axis=1)
    return (pieces > 7) * 1 + (pieces > 9) + (pieces > 12) + PHASES * (np.abs(boards) == 2).any(1)


def judged(each, group):
    """The sum of the 16 outputs that belong to each position's expert. each: positions x 16 * experts."""
    experts = each.shape[1] // 16
    if experts == 1:
        return each.sum(1)
    return each.view(len(each), experts, 16).sum(2).gather(1, (group % experts)[:, None])[:, 0]


def _fit_once(hidden, epochs, batch, train, idx, base, target, held_out, show, experts=1, group=None):
    import torch
    dev = idx.device
    if dev.type == 'mps':  # no EmbeddingBag there; the same sum in two steps
        emb = torch.nn.Embedding(129, hidden, padding_idx=128).to(dev)
        total = lambda i: emb(i).sum(1)
    else:
        emb = total = torch.nn.EmbeddingBag(129, hidden, mode='sum', padding_idx=128).to(dev)
    torch.nn.init.normal_(emb.weight, std=0.1)
    with torch.no_grad():
        emb.weight[128] = 0
    b1 = torch.nn.Parameter(torch.full((hidden,), 0.3, device=dev))
    l2 = torch.nn.Linear(hidden, 16).to(dev)
    l3 = torch.nn.Linear(16, 1, bias=False).to(dev)
    with torch.no_grad():
        # Pairs of equal neurons with opposite output weights: the sum starts at zero, exactly the table evaluation, and
        # there are always neurons that can lower a score. Starting all output weights at zero often made all 16
        # positive, a trap: such a network can only raise scores (docs/model/network-that-could-only-say-yes.md).
        l2.weight[8:], l2.bias[8:] = l2.weight[:8], l2.bias[:8]
        l3.weight[0, :8], l3.weight[0, 8:] = 0.1, -0.1
    params = [*emb.parameters(), b1, *l2.parameters(), *l3.parameters()]
    # With experts, l2 and l3 are what they have in common and `own` is how each differs, zero at first. A phase with few
    # positions so learns from all the others as well. They are added up when the network is saved.
    own = [torch.nn.Parameter(torch.zeros(experts, *t.shape, device=dev)) for t in (l2.weight, l2.bias, l3.weight[0])] if experts > 1 else []
    params += own

    def layers():
        """Weights, biases and output weights with 16 rows for each expert."""
        shared = l2.weight, l2.bias, l3.weight[0]
        return [(s + o).flatten(0, 1) for s, o in zip(shared, own)] if own else shared
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    steps = epochs * (len(train) // batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)

    def logits(rows):
        a = (total(idx[rows].long()) + b1).clamp(0, 1)
        w2, b2, w3 = layers()
        return (base[rows] + 100 * judged(torch.relu(torch.nn.functional.linear(a, w2, b2)) * w3, group[rows] if own else None)) / SCALE

    begun = time.time()
    for e in range(epochs):
        for rows in train[torch.randperm(len(train), device=dev)].split(batch):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits(rows), target[rows])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if e % 5 == 4 or e == epochs - 1:
            found = held_out(logits)
            show(found, f" (epoch {e + 1}, {time.time() - begun:.0f}s)")
    n = lambda t: t.detach().cpu().numpy().astype(np.float32)
    w2, b2, w3 = layers()
    return found, dict(w1=n(emb.weight[:128]), b1=n(b1), w2=n(w2.T), b2=n(b2), w3=n(w3))


@nb.njit
def _table_scores(boards, weights):
    out = np.zeros(len(boards), np.float32)
    for i in range(len(boards)):
        out[i] = evaluate_table(boards[i], weights)
    return out


def speed(net, nodes=200000):
    """Nodes per second on a few opening and middle-game boards."""
    ab, start, total, spent = AlphaBeta(net=net or empty_net()), np.zeros(32, np.int8), 0, 0
    _seed(7)
    for plies in (0, 4, 8, 12, 16, 20):
        if _start(start, plies, ab.outs, ab.acts):
            ab.reset()
            ab.search(start, max_nodes=100)
            begun = time.perf_counter()
            total += ab.search(start, max_nodes=nodes)[3]
            spent += time.perf_counter() - begun
    return total / spent


def match_worker(job):
    seed, pairs, nodes, against, starts = job
    given = np.load(starts)['boards'] if starts else None
    p, rng = Player(load_net(NET), against and load_net(against)), np.random.default_rng(seed)
    _seed(seed % 2 ** 31)
    start, scores = np.zeros(32, np.int8), []
    while len(scores) < 2 * pairs:
        if given is not None:
            start[:] = given[rng.integers(len(given))]
        elif not _start(start, int(rng.integers(4, 9)), p.outs, p.acts):
            continue
        for swap in (False, True):
            result = p.play(start, nodes, swap=swap)[1]
            result = 0 if result == 9 else result
            scores.append(((-result if swap else result) + 1) / 2)
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['data', 'fit', 'match'])
    ap.add_argument('--minutes', type=float, default=10)
    ap.add_argument('--nodes', type=int, default=2000)
    ap.add_argument('--pairs', type=int, default=200)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--use-net', metavar='FILE', help='make games with this network, such as makhos/engine/weights/net_v3.npz')
    ap.add_argument('--starts', metavar='FILE', help='start the games from these boards, such as data/backward_starts.npz')
    ap.add_argument('--against', help='network file to play against instead of the table alone')
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=30, help='passes over all positions')
    ap.add_argument('--teacher', metavar='FILE', nargs='+', help='fit: learn mostly from this big network, such as data/teacher.pt, or from two')
    ap.add_argument('--mix', type=float, default=0.8, help='share of the first of two teachers')
    ap.add_argument('--trust', type=float, default=0.75, help="share of the teacher's answer in the target")
    ap.add_argument('--out', metavar='FILE', help='fit: write the network here instead of data/nnue_net.npz')
    ap.add_argument('--experts', type=int, choices=[1, 4, 8], default=1, help='fit: output networks, by pieces left (4) and kings (8)')
    ap.add_argument('--exact', action='store_true', help='fit: true results for positions with 6 pieces, from data/table6')
    ap.add_argument('--tries', type=int, default=3, help='random starts to fit; the best one is kept')
    args = ap.parse_args()
    seeds = [int(time.time()) * 100 + i for i in range(args.workers)]
    if args.step == 'fit':
        fit(args.hidden, epochs=args.epochs, tries=args.tries, teacher=args.teacher, trust=args.trust, out=args.out, mix=args.mix, experts=args.experts, exact=args.exact)
    elif args.step == 'data':
        with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
            done = list(pool.map(data_worker, [(s, args.minutes * 60, args.nodes, args.use_net, args.starts) for s in seeds]))
        print(f"{sum(d[0] for d in done):,} games, {sum(d[1] for d in done):,} positions")
    else:
        fast, slow = speed(args.against and load_net(args.against)), speed(load_net(NET))
        for label, mine in (('equal nodes', args.nodes), ('equal time', int(args.nodes * slow / fast))):
            each = math.ceil(args.pairs / args.workers)
            with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
                s = np.concatenate(list(pool.map(match_worker, [(x, each, (mine, args.nodes), args.against, args.starts) for x in seeds])))
            margin = 1.96 * s.reshape(-1, 2).mean(1).std(ddof=1) / math.sqrt(len(s) / 2)
            print(f"{label}: new network {mine} nodes, opponent {args.nodes}: +{(s == 1).sum()} ={(s == .5).sum()} "
                  f"-{(s == 0).sum()} | score {s.mean():.1%} ± {margin:.1%}", flush=True)
        print(f"speed: opponent {fast:,.0f} nodes/s, new network {slow:,.0f} nodes/s")
