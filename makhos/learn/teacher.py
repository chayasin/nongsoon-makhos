"""
A big network as a teacher. It is far too slow for the search, but it can study every position of all rounds on the GPU
and see the board as 8x8 squares. If it judges unseen games clearly better than the small network, its answers are
better targets than those of a quick search.

    python -m makhos.learn.teacher --minutes 30

Compare its last line with "network in use" and "kept" of `python -m makhos.learn.nnue fit`: same games held out, same measures.
"""
import argparse
import glob
import os
import time
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from makhos.paths import DATA, GAMES
from makhos.engine.alphabeta import AlphaBeta
from makhos.learn.nnue import NO_RESULT, SCALE, _table_scores, device

TEACHER = os.path.join(DATA, 'teacher.pt')
SQUARES = torch.tensor([r * 8 + c for r in range(8) for c in range(8) if (r + c) % 2])  # the 32 squares on 8x8


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a, self.b = (nn.Conv2d(width, width, 3, padding=1, bias=False) for _ in range(2))
        self.na, self.nb = nn.BatchNorm2d(width), nn.BatchNorm2d(width)

    def forward(self, x):
        return F.relu(x + self.nb(self.b(F.relu(self.na(self.a(x))))))


class Teacher(nn.Module):
    """Two answers per board: the winning chance a search would give, and the expected result of the game."""

    def __init__(self, width=96, blocks=8):
        super().__init__()
        self.size = width, blocks
        self.first = nn.Sequential(nn.Conv2d(5, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        self.blocks = nn.Sequential(*(Block(width) for _ in range(blocks)))
        self.last = nn.Sequential(nn.Conv2d(width, 8, 1), nn.ReLU(), nn.Flatten(), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 2))
        self.register_buffer('squares', SQUARES)

    def forward(self, boards, base):
        """boards: int8 (n, 32), side to move; base: table score / SCALE. Returns two logits per board."""
        x = torch.zeros(len(boards), 5, 64, device=boards.device)
        for i, kind in enumerate((1, 2, -1, -2)):
            x[:, i, self.squares] = (boards == kind).float()
        x[:, 4, self.squares] = 1
        return base[:, None] + self.last(self.blocks(self.first(x.view(-1, 5, 8, 8))))


def load_data(dev):
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(GAMES, '*.npz')))]
    boards, scores, results = (np.concatenate([d[k] for d in parts]) for k in ('boards', 'scores', 'results'))
    held = np.concatenate([d['games'] % 20 == 0 for d in parts])
    base = torch.from_numpy(_table_scores(boards, AlphaBeta().weights) / SCALE).float()
    value = torch.sigmoid(torch.from_numpy(scores.astype(np.float32)) / SCALE)
    outcome = torch.where(torch.from_numpy(results != NO_RESULT), torch.from_numpy((results.astype(np.float32) + 1) / 2), value)
    return [t.to(dev) for t in (torch.from_numpy(boards), base, value, outcome, torch.from_numpy(held))]


def measure(net, boards, base, value, outcome, rows):
    net.eval()
    with torch.no_grad(), torch.autocast('cuda', enabled=boards.is_cuda):
        p = torch.cat([torch.sigmoid(net(boards[r], base[r]).float()) for r in rows.split(16384)])
    net.train()
    p = (0.7 * p[:, 0] + 0.3 * p[:, 1]).clamp(1e-6, 1 - 1e-6)  # the same mixture as the small network's target
    v, y = value[rows], outcome[rows]
    return F.binary_cross_entropy(p, y).item(), ((p - v) ** 2).mean().sqrt().item(), F.binary_cross_entropy(p, 0.7 * v + 0.3 * y).item()


def answers(path, boards, base):
    """
    The teacher's opinion of numpy boards, as the small network's target: 0.7 search + 0.3 result. base: table score / SCALE.
    Kept in `path`.answers.npz, because asking about 17 million boards takes minutes, and used again for the same boards and teacher.
    """
    dev = base.device
    kept, mark = path + '.answers.npz', np.array([len(boards), zlib.crc32(boards.tobytes()), int(os.path.getmtime(path))])
    if os.path.exists(kept):
        with np.load(kept) as saved:
            if np.array_equal(saved['mark'][:2], mark[:2]) and saved['mark'][2] >= mark[2]:
                return torch.from_numpy(saved['said']).to(dev)
    net = load(path, dev).to(memory_format=torch.channels_last)  # a quarter faster than the usual order
    net.eval()
    out = torch.empty(len(boards), device=dev)
    with torch.no_grad(), torch.autocast('cuda', enabled=dev.type == 'cuda'):
        for i in range(0, len(boards), 16384):
            p = torch.sigmoid(net(torch.from_numpy(boards[i:i + 16384]).to(dev), base[i:i + 16384]).float())
            out[i:i + 16384] = 0.7 * p[:, 0] + 0.3 * p[:, 1]
    mark[2] = int(time.time())
    np.savez(kept, mark=mark, said=out.cpu().numpy())
    return out


def load(path, dev):
    saved = torch.load(path, map_location=dev, weights_only=True)
    if 'design' in saved:
        from makhos.learn.teacher_designs import DESIGNS
        net = DESIGNS[saved['design']]().to(dev)
    else:
        net = Teacher(*saved['size']).to(dev)
    net.load_state_dict(saved['weights'])
    return net


def train(minutes, width, blocks, batch, rate, out, start=None):
    dev = device()
    boards, base, value, outcome, held = load_data(dev)
    rows, test = torch.nonzero(~held)[:, 0], torch.nonzero(held)[:, 0]
    some = test[torch.randperm(len(test), device=dev)[:100000]]
    torch.manual_seed(0)
    net = load(start, dev) if start else Teacher(width, blocks).to(dev)
    if start:
        print("continuing: outcome loss %.4f, error against search %.4f, target loss %.4f" % measure(net, boards, base, value, outcome, some), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-3)
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
    print(f"{len(boards):,} positions, teacher with {sum(p.numel() for p in net.parameters()):,} weights", flush=True)
    begun, seen, told = time.time(), 0, 0
    while (done := (time.time() - begun) / (60 * minutes)) < 1:
        for r in rows[torch.randperm(len(rows), device=dev)].split(batch):
            done = (time.time() - begun) / (60 * minutes)
            if done >= 1:
                break
            for g in opt.param_groups:  # warm up briefly, then fade out by the clock
                g['lr'] = rate * min(1, seen / 2e6 + 0.05) * (0.5 * (1 + np.cos(np.pi * done)) + 0.01)
            with torch.autocast('cuda', enabled=dev == 'cuda'):
                z = net(boards[r], base[r])
                loss = F.binary_cross_entropy_with_logits(z.float(), torch.stack([value[r], outcome[r]], 1))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            seen += len(r)
            if done >= told + 0.1:
                told += 0.1
                print(f"{done:.0%}%, {seen / len(rows):.1f} passes: outcome loss %.4f, error against search %.4f, target loss %.4f"
                      % measure(net, boards, base, value, outcome, some), flush=True)
    torch.save({'size': net.size, 'weights': net.state_dict()}, out)
    print("all held-out games: outcome loss %.4f, error against search %.4f, target loss %.4f"
          % measure(net, boards, base, value, outcome, test), f"({seen / (time.time() - begun):,.0f} positions/s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--minutes', type=float, default=30)
    ap.add_argument('--width', type=int, default=96)
    ap.add_argument('--blocks', type=int, default=8)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--rate', type=float, default=2e-3)
    ap.add_argument('--start', metavar='FILE', help='continue from this teacher; its size is used, and half the usual --rate is a good choice')
    ap.add_argument('--out', default=TEACHER)
    a = ap.parse_args()
    train(a.minutes, a.width, a.blocks, a.batch, a.rate, a.out, a.start)
