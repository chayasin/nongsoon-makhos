"""
Learn how likely a ทิ้งร่ม (play/umbrella.py) is soon, from self-play games.

    python -m train.umbrella label --minutes 8      look for them in whole games
    python -m train.umbrella fit                    train on the GPU, test on held-out games

Outputs: chance that the side to move, and that the other side, has one within the next AHEAD recorded positions.
The position itself does not count, so the network has to see it coming.
"""
import argparse
import glob
import os
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LABELS = os.path.join(ROOT, 'data', 'umbrella_labels.npz')
NET = os.path.join(ROOT, 'data', 'umbrella_net.npz')
AHEAD = 6


def same_side(a, b):
    """Whether two neighbouring positions of a game are seen by the same player: most pieces have not moved."""
    return np.count_nonzero(a == b) > np.count_nonzero(a == -b[::-1])


def label(minutes):
    from play.umbrella import find
    rng, end = np.random.default_rng(1), time.time() + 60 * minutes
    boards, labels, games, count, checks = [], [], [], 0, []
    files = rng.permutation(sorted(glob.glob(os.path.join(ROOT, 'data', 'nnue', '*.npz'))))
    for path in files:
        d = np.load(path)
        b, g, r = d['boards'], d['games'], d['results']
        starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        spans = list(zip(starts, np.r_[starts[1:], len(g)]))
        rng.shuffle(spans)
        for s, e in spans[:len(spans) // 4]:
            if time.time() > end:
                break
            has = np.array([bool(find(x)) for x in b[s:e]])
            side = np.zeros(e - s, bool)
            for i in range(1, e - s):
                side[i] = side[i - 1] ^ (not same_side(b[s + i - 1], b[s + i]))
                if r[s + i] and r[s + i - 1]:
                    checks.append((side[i] == side[i - 1]) == (r[s + i] == r[s + i - 1]))
            for i in range(e - s - 1):
                later = slice(i + 1, i + 1 + AHEAD)
                mine = side[later] == side[i]
                boards.append(b[s + i])
                labels.append((has[later][mine].any(), has[later][~mine].any()))
                games.append(count)
            count += 1
    print(f"{count} games, {len(boards)} positions; side to move recovered correctly in {np.mean(checks):.2%} of decided games")
    print("share with a chance soon (mover, other):", np.mean(labels, 0).round(4))
    np.savez_compressed(LABELS, boards=np.array(boards, np.int8), labels=np.array(labels), games=np.array(games))


def features(boards):
    return np.concatenate([boards == 1, boards == 2, boards == -1, boards == -2], 1).astype(np.float32)


def auc(p, y):
    order = np.argsort(p, kind='stable')
    rank = np.empty(len(p)); rank[order] = np.arange(1, len(p) + 1)
    n = y.sum()
    return (rank[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def fit(epochs=25, batch=4096):
    import torch
    from torch import nn
    d = np.load(LABELS)
    x, y, test = features(d['boards']), d['labels'], d['games'] % 10 == 0
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    X, Y = torch.tensor(x[~test], device=dev), torch.tensor(y[~test], dtype=torch.float32, device=dev)
    net = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 2)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        for i in torch.randperm(len(X), device=dev).split(batch):
            opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(net(X[i]), Y[i]).backward(); opt.step()
        plan.step()
    net.eval()
    with torch.inference_mode():
        p = net(torch.tensor(x[test], device=dev)).sigmoid().cpu().numpy()
    pieces = np.count_nonzero(d['boards'][test], axis=1)
    by_count = np.array([y[~test][np.count_nonzero(d['boards'][~test], axis=1) == k].mean(0) if k in pieces else (0, 0) for k in range(33)])
    for k, who in enumerate(('mover', 'other')):
        t = y[test][:, k]
        top = np.argsort(p[:, k])[-len(p) // 10:]
        print(f"{who}: held-out AUC {auc(p[:, k], t):.3f} (piece count alone {auc(by_count[pieces][:, k], t):.3f}); "
              f"average {t.mean():.2%}, in the top tenth {t[top].mean():.2%}")
    lin = [m for m in net if isinstance(m, nn.Linear)]
    np.savez(NET, **{f'{n}{i}': getattr(m, a).detach().cpu().numpy() for i, m in enumerate(lin) for n, a in (('w', 'weight'), ('b', 'bias'))})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['label', 'fit'])
    ap.add_argument('--minutes', type=float, default=8)
    args = ap.parse_args()
    label(args.minutes) if args.step == 'label' else fit()
