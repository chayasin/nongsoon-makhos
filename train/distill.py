"""
Teach the board-aware network from alpha-beta search (engine/alphabeta.py) and the exact endgame
tablebase. The old architecture is trained on identical batches, as a fair control.

    python train/distill.py --label --minutes 14      # write labelled boards to data/ab_labels/
    python train/distill.py                           # train both networks on them and compare
    python train/distill.py --compare NEW CONTROL     # only measure two saved checkpoints
    python train/distill.py --search-match NEW OLD    # games with search, any checkpoint format
"""
import argparse
import concurrent.futures
import glob
import json
import os
import re
import sys
import time

import numba as nb
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine import tablebase as tb
from engine.alphabeta import DECIDED, WIN, AlphaBeta
from models.loader import build_model, load_model, save_model
from rl_env.makhos_env import MakhosEnv
from train import curriculum

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LABEL_DIR = os.path.join(ROOT, 'data', 'ab_labels')
HOLDOUT = 50  # one board in 50, chosen by hash, is never trained on
MAX_CHOICES = 48  # boards with more legal moves are not labelled
VALUE_SCALE = 200  # value = tanh(score / VALUE_SCALE); one man (100) is worth 0.46
POLICY_SCALE = 15  # policy = softmax(score / POLICY_SCALE)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
_HASH = np.random.default_rng(20240607).integers(1, 2 ** 61, 32, dtype=np.int64) | 1


def latest_checkpoint():
    paths = glob.glob(os.path.join(ROOT, 'models', 'makhos_iter_*.pt'))
    return max(paths, key=lambda p: int(re.search(r'iter_(\d+)\.pt$', p).group(1)))


def is_heldout(boards):
    h = (boards.astype(np.int64) * _HASH).sum(1)
    return ((h ^ (h >> 31)) & 0x7FFFFFFF) % HOLDOUT == 0


# ---------- Alpha-beta labels ----------

def label_games(job):
    """
    Worker: play alpha-beta games until the deadline and keep the score of every legal move.
    Half the games start from the opening after 0-10 random moves, half from the middle-game book.
    Moves are drawn from the scores at a temperature chosen per game, and one in ten is random.
    """
    path, seed, nodes, minutes = job
    rng = np.random.default_rng(seed)
    book = np.stack([np.frombuffer(k, np.int8) for k in curriculum.load_midgame_book()])
    opening = MakhosEnv()._get_perspective_board()
    engine = AlphaBeta()
    engine.analyse(opening, max_nodes=100)  # compile before the clock starts
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    boards, actions, scores, depths, seen = [], [], [], [], set()
    end = time.time() + minutes * 60
    while time.time() < end:
        from_opening = rng.random() < 0.5
        board = (opening if from_opening else book[rng.integers(len(book))]).copy()
        random_plies = rng.integers(0, 11) if from_opening else 0
        temperature = rng.choice([1, 20, 60])
        for ply in range(100):
            n = tb.generate(board, out, acts)
            if n == 0 or np.count_nonzero(board) <= tb.MAX_PIECES:
                break
            pick = rng.integers(n)
            if 1 < n <= MAX_CHOICES and ply >= random_plies:
                key = board.tobytes()
                if key in seen:
                    if rng.random() < 0.5:
                        break
                else:
                    moves, values, depth, _ = engine.analyse(board, max_nodes=nodes)
                    if depth:
                        seen.add(key)
                        boards.append(board.copy()), depths.append(depth)
                        actions.append(np.pad(moves, (0, MAX_CHOICES - n), constant_values=-1).astype(np.int16))
                        scores.append(np.pad(values, (0, MAX_CHOICES - n)).astype(np.int16))
                        if rng.random() >= 0.1:
                            v = np.clip(values, -1000, 1000) / temperature
                            q = np.exp(v - v.max())
                            pick = rng.choice(n, p=q / q.sum())
            board = -out[pick][::-1]
    np.savez(path, boards=np.stack(boards), actions=np.stack(actions), scores=np.stack(scores),
             depths=np.array(depths, np.int8), nodes=nodes, seed=seed)
    return len(boards), float(np.mean(depths))


def make_labels(nodes, minutes, workers, seed):
    os.makedirs(LABEL_DIR, exist_ok=True)
    jobs = [(os.path.join(LABEL_DIR, f'n{nodes}_s{seed + w}.npz'), seed + w, nodes, minutes) for w in range(workers)]
    for path, *_ in jobs:
        if os.path.exists(path):
            sys.exit(f"{path} already exists; choose another --seed")
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        for count, depth in pool.map(label_games, jobs):
            print(f"{count:,} boards, mean depth {depth:.1f}, {count / minutes / 60:.0f} per second", flush=True)


def load_labels(paths):
    parts = [np.load(p) for p in paths]
    boards, actions, scores = (np.concatenate([p[k] for p in parts]) for k in ('boards', 'actions', 'scores'))
    first = np.unique(np.ascontiguousarray(boards).view(np.dtype((np.void, 32)))[:, 0], return_index=True)[1]
    return boards[first], actions[first], scores[first]


def child_labels(boards, actions, scores):
    """The position after every labelled move, seen by the opponent, with the negated score."""
    used = actions >= 0
    kids = np.zeros((int(used.sum()) + tb.MAX_MOVES, 32), np.int8)
    owner, acts = np.zeros(len(kids), np.int64), np.zeros(len(kids), np.int64)
    n = _children(boards, kids, owner, acts)
    assert n == used.sum() and (acts[:n] == actions[used]).all()  # same move order as analyse()
    kids, values = kids[:n], squash(-scores[used])
    keep = (kids > 0).any(1) & ~is_heldout(kids)
    return kids[keep], values[keep]


def squash(scores):
    scores = scores.astype(np.float32)
    return np.where(np.abs(scores) > DECIDED, np.sign(scores), np.tanh(scores / VALUE_SCALE)).astype(np.float32)


def policy_scores(scores):
    """Limit scores for the policy target: any proven win beats any evaluation, quicker wins first."""
    scores = scores.astype(np.float32)
    decided = np.sign(scores) * (1600 - 3 * (WIN - np.abs(scores)))
    return np.where(np.abs(scores) > DECIDED, decided, np.clip(scores, -1000, 1000)).astype(np.float32)


def policy_target(actions, scores):
    """(B, 1024) probabilities. Capture routes sharing an action count once, at their best score."""
    logits = torch.full((len(actions), 1025), -float('inf'), device=actions.device)
    logits.scatter_reduce_(1, torch.where(actions < 0, 1024, actions).long(), scores / POLICY_SCALE, 'amax')
    return torch.softmax(logits[:, :1024], 1)


def endgame_boards(table, count, seed, chunk=20000):
    """Exact samples. The policy is uniform over the best moves, so one bit per move is enough."""
    boards, bits, values = [], [], []
    for i in range(0, count, chunk):
        b, p, v, _ = curriculum.sample_endgames(table, chunk, seed=seed + i // chunk)
        boards.append(b), bits.append(np.packbits(p > 0, axis=1)), values.append(v)
    return np.concatenate(boards), np.concatenate(bits), np.concatenate(values)


def unpack(bits):
    shifts = torch.arange(7, -1, -1, device=bits.device, dtype=torch.uint8)
    return ((bits[:, :, None] >> shifts) & 1).flatten(1).bool()


# ---------- Training ----------

def train(model, labels, kids, endgame, samples, batch, lr, seed):
    """
    Each batch is half labelled boards, a quarter positions after a labelled move (value only) and
    a quarter exact endgames. Both networks use the same seed, so they see identical batches.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = samples // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(seed)
    quarter = batch // 4
    boards, actions, scores = labels
    p_scores, values = policy_scores(scores), squash(np.where(actions >= 0, scores, -WIN).max(1))
    model.train()
    start, log, seen = time.time(), torch.zeros(3, device=DEVICE), 0

    def gpu(a):
        return torch.from_numpy(a).to(DEVICE)

    for step in range(1, steps + 1):
        i = rng.integers(len(boards), size=batch - 2 * quarter)
        j = rng.integers(len(kids[0]), size=quarter)
        k = rng.integers(len(endgame[0]), size=quarter)
        best = unpack(gpu(endgame[1][k])).float()
        policy = torch.cat([policy_target(gpu(actions[i]), gpu(p_scores[i])), best / best.sum(1, keepdim=True)])
        x = torch.cat([gpu(boards[i]), gpu(endgame[0][k]), gpu(kids[0][j])])
        value = torch.cat([gpu(values[i]), gpu(endgame[2][k]), gpu(kids[1][j])])
        with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE == 'cuda'):
            p, v = model(x)
        p_loss = -(policy * F.log_softmax(p[:len(policy)].float(), 1)).sum(1).mean()
        v_loss = F.mse_loss(v[:, 0].float(), value)
        opt.zero_grad(set_to_none=True)
        (p_loss + v_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        log += torch.stack([p_loss.detach(), v_loss.detach(), torch.ones((), device=DEVICE)])
        if step % max(1, steps // 10) == 0:
            pl, vl, n = log.tolist()
            log.zero_()
            print(f"  {step * batch / 1e6:5.1f}M samples | policy {pl / n:.4f} value {vl / n:.4f} "
                  f"| {time.time() - start:.0f}s", flush=True)
    return model.eval()


# ---------- Measurement ----------

@torch.no_grad()
def agreement(model, labels):
    """Match with alpha-beta on held-out boards. Regret is in hundredths of a man, capped at 1000."""
    boards, actions, scores = labels
    same, regret, pred = [], [], []
    for i in range(0, len(boards), 4096):
        logits, value = model(torch.from_numpy(boards[i:i + 4096]).to(DEVICE))
        a = torch.from_numpy(actions[i:i + 4096]).to(DEVICE).long()
        picked = logits.float().gather(1, a.clamp_min(0)).masked_fill(a < 0, -float('inf')).argmax(1)
        picked = picked.cpu().numpy()
        s = np.where(actions[i:i + 4096] >= 0, scores[i:i + 4096].astype(np.int64), -WIN)
        chosen = s[np.arange(len(s)), picked]
        same.append(chosen == s.max(1))
        regret.append(np.clip(s.max(1), -1000, 1000) - np.clip(chosen, -1000, 1000))
        pred.append(value[:, 0].float().cpu().numpy())
    pred, target = np.concatenate(pred), squash(np.where(actions >= 0, scores, -WIN).max(1))
    return {'best_move': float(np.concatenate(same).mean()), 'regret': float(np.concatenate(regret).mean()),
            'value_error': float(np.abs(pred - target).mean()),
            'value_correlation': float(np.corrcoef(pred, target)[0, 1])}


@nb.njit(cache=True)
def _children(boards, kids, owner, acts_out):
    out, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    n = 0
    for g in range(len(boards)):
        for i in range(tb.generate(boards[g], out, acts)):
            kids[n] = -out[i][::-1]
            owner[n] = g
            acts_out[n] = acts[i]
            n += 1
    return n


@torch.no_grad()
def _choose(model, boards, lookahead):
    """Best move by policy alone, or by the value of the position after each move."""
    kids = np.zeros((len(boards) * 64 + tb.MAX_MOVES, 32), np.int8)
    owner, acts = np.zeros(len(kids), np.int64), np.zeros(len(kids), np.int64)
    n = _children(boards, kids, owner, acts)
    kids, owner, acts = kids[:n], owner[:n], acts[:n]
    if lookahead:
        score = -torch.cat([model(torch.from_numpy(kids[i:i + 4096]).to(DEVICE))[1][:, 0]
                            for i in range(0, n, 4096)]).float().cpu().numpy()
        score[~(kids > 0).any(1)] = 2  # opponent has nothing left
    else:
        logits = model(torch.from_numpy(boards).to(DEVICE))[0].float().cpu().numpy()
        score = logits[owner, acts]
    actions = np.full(len(boards), -1)
    order = np.argsort(score, kind='stable')
    actions[owner[order]] = acts[order]  # the highest score is written last
    return actions


def match(a, b, table, starts, lookahead, plies=120):
    """
    Score of a against b without search. Each start is played twice with sides swapped.
    The tablebase settles covered endgames; unfinished games are draws.
    """
    boards = np.concatenate([starts, starts])
    a_to_move = np.arange(len(boards)) < len(starts)
    result, live = np.full(len(boards), 0.5), np.arange(len(boards))
    for _ in range(plies):
        actions = np.full(len(live), -1)
        for model, turn in ((a, True), (b, False)):
            pick = a_to_move[live] == turn
            if pick.any():
                actions[pick] = _choose(model, boards[live[pick]], lookahead)
        stuck = live[actions < 0]  # no legal move loses
        result[stuck] = np.where(a_to_move[stuck], 0.0, 1.0)
        live, actions = live[actions >= 0], actions[actions >= 0]
        moved = boards[live]
        curriculum._apply_batch(moved, actions)
        boards[live] = moved
        a_to_move[live] = ~a_to_move[live]
        done = np.zeros(len(live), bool)
        for k, g in enumerate(live):
            if np.count_nonzero(boards[g]) <= tb.MAX_PIECES:
                exact = tb.probe(table, boards[g])
                if exact is not None:
                    result[g] = ((exact if a_to_move[g] else -exact) + 1) / 2
                    done[k] = True
        live = live[~done]
        if not len(live):
            break
    pairs = result.reshape(2, -1).mean(0)
    return {'score': float(result.mean()), 'margin': float(1.96 * pairs.std(ddof=1) / len(pairs) ** 0.5),
            'win': int((result == 1).sum()), 'draw': int((result == .5).sum()), 'loss': int((result == 0).sum()),
            'unfinished': len(live)}


@torch.no_grad()
def speed(model, batch=4096):
    """GPU boards per second in large batches, and CPU milliseconds for one board on one thread."""
    result = {}
    if DEVICE == 'cuda':
        x = torch.randint(-2, 3, (batch, 32), device=DEVICE, dtype=torch.int8)
        for name, amp in (('gpu_boards_per_s', False), ('gpu_boards_per_s_fp16', True)):
            with torch.autocast('cuda', torch.float16, enabled=amp):
                for _ in range(20):
                    model(x)
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(50):
                    model(x)
                torch.cuda.synchronize()
            result[name] = round(50 * batch / (time.perf_counter() - t))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    cpu, x = model.to('cpu'), torch.randint(-2, 3, (1, 32)).float()
    times = []
    for _ in range(400):
        t = time.perf_counter()
        cpu(x)
        times.append(time.perf_counter() - t)
    torch.set_num_threads(threads)
    model.to(DEVICE)
    result['cpu_ms_per_board'] = round(float(np.median(times[50:])) * 1000, 3)
    return result


def endgame_accuracy(model, table, repeats=5):
    """Average over several held-out draws; one large draw would need too much GPU memory."""
    runs = [curriculum.endgame_accuracy(model, table, seed=s) for s in range(repeats)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def report(models, table, heldout):
    for name, model in models.items():
        print(f"{name}: endgame {rounded(endgame_accuracy(model, table))}")
        print(f"{name}: agreement with alpha-beta {rounded(agreement(model, heldout))}")
        print(f"{name}: speed {speed(model)}", flush=True)


def play_matches(first, rivals, table, starts):
    for name, rival in rivals.items():
        for lookahead in (False, True):
            result = rounded(match(first, rival, table, starts, lookahead))
            print(f"match vs {name}, {'one-move lookahead' if lookahead else 'policy only'}: {result}", flush=True)


def _search_game(job):
    from scripts import evaluate
    evaluate.load_model = load_model  # accept every checkpoint format
    return evaluate.play(job)


def search_match(new, old, pairs, sims, workers=3):
    """Games with the same tree search for both sides, using the rules of scripts/evaluate.py."""
    import concurrent.futures
    import random
    from scripts import evaluate
    random.seed(0)
    rng = np.random.default_rng(0)
    starts = {'opening': [evaluate.random_opening(rng) for _ in range(pairs)],
              'middle game': curriculum.sample_midgame_envs(curriculum.load_midgame_book(), pairs)}
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        for phase, envs in starts.items():
            jobs = [(old, new, e._get_perspective_board(), side, sims) for e in envs for side in (1, -1)]
            t = time.time()
            scores = np.array(list(pool.map(_search_game, jobs)))
            margin = 1.96 * scores.reshape(-1, 2).mean(1).std(ddof=1) / pairs ** 0.5
            print(f"{os.path.basename(new)} vs {os.path.basename(old)}, {sims} simulations, {phase}: "
                  f"+{(scores == 1).sum()} ={(scores == .5).sum()} -{(scores == 0).sum()} | "
                  f"score {scores.mean():.1%} ± {margin:.1%} | {time.time() - t:.0f}s", flush=True)


def rounded(d):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}


def match_starts(boards, count=2000):
    pieces = np.count_nonzero(boards, axis=1)
    return boards[(pieces >= 8) & (np.abs((boards > 0).sum(1) - (boards < 0).sum(1)) <= 1)][:count]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', action='store_true')
    ap.add_argument('--nodes', type=int, default=5000)
    ap.add_argument('--minutes', type=float, default=14)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--endgames', type=int, default=2_000_000)
    ap.add_argument('--samples', type=int, default=24_000_000)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--channels', type=int, default=64)
    ap.add_argument('--blocks', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'models', 'makhos_res_1.pt'))
    ap.add_argument('--control-out', default=os.path.join(ROOT, 'models', 'makhos_res_1_control.pt'))
    ap.add_argument('--compare', nargs=2, metavar=('NEW', 'CONTROL'))
    ap.add_argument('--search-match', nargs=2, metavar=('NEW', 'OLD'))
    ap.add_argument('--pairs', type=int, default=40, help='starting positions per phase in --search-match')
    ap.add_argument('--sims', type=int, default=40)
    args = ap.parse_args()
    if args.search_match:
        search_match(*args.search_match, args.pairs, args.sims)
        sys.exit()
    print(json.dumps(vars(args) | {'device': DEVICE, 'torch': torch.__version__}), flush=True)
    if args.label:
        make_labels(args.nodes, args.minutes, args.workers, args.seed)
        sys.exit()

    torch.set_num_threads(2)
    if DEVICE == 'cuda':
        torch.cuda.set_per_process_memory_fraction(2 / 8.0)
    paths = sorted(glob.glob(os.path.join(LABEL_DIR, '*.npz')))
    labels, table = load_labels(paths), tb.load()
    out = is_heldout(labels[0])
    heldout, labels = [a[out] for a in labels], [a[~out] for a in labels]
    print(f"{len(paths)} label files: {len(labels[0]):,} boards to train on, {len(heldout[0]):,} held out", flush=True)

    if args.compare:
        new, control = (load_model(p, DEVICE) for p in args.compare)
    else:
        for path in (args.out, args.control_out):
            if os.path.exists(path):
                sys.exit(f"{path} already exists; choose another name")
        kids = child_labels(*labels)
        endgame = endgame_boards(table, args.endgames, args.seed)
        print(f"{len(kids[0]):,} positions after a move, {len(endgame[0]):,} exact endgames", flush=True)
        trained = []
        for arch, config, path in (('mlp', {}, args.control_out),
                                   ('resnet', {'channels': args.channels, 'blocks': args.blocks}, args.out)):
            torch.manual_seed(args.seed)
            print(f"Training {arch} {config}", flush=True)
            model = build_model(arch, config).to(DEVICE)
            train(model, labels, kids, endgame, args.samples, args.batch, args.lr, args.seed)
            save_model(model, path)
            print(f"Saved {path}", flush=True)
            trained.append(model)
        control, new = trained

    latest = load_model(latest_checkpoint(), DEVICE)
    report({'new': new, 'control': control, os.path.basename(latest_checkpoint()): latest}, table, heldout)
    starts = match_starts(heldout[0])
    print(f"Match starts: {len(starts):,}")
    play_matches(new, {'control': control, os.path.basename(latest_checkpoint()): latest}, table, starts)
