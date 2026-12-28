"""
Which design makes the best teacher? Each gets the same time on the same positions and is judged on the same held-out games.

    python -m makhos.learn.teacher_designs --minutes 7

square   the design of teacher.py: 8x8 with half the squares unused
packed   only the 32 squares, 8 rows of 4: less work, so a bigger network in the same time; every second block also sees the whole board
diagonal the board turned by 45 degrees: neighbours along diagonals are neighbours on the grid, and a king's line is a row or a column
looking  attention: every square looks at every other one, with a learned bias for each pair of squares
"""
import argparse
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from makhos.learn.teacher import Teacher, load, load_data, measure

ROW = torch.arange(32) // 4
COL = (torch.arange(32) % 4) * 2 + (ROW % 2 == 0).long()


def planes(boards):
    return torch.stack([(boards == kind).float() for kind in (1, 2, -1, -2)], 1)


class Mixing(nn.Module):
    """A residual block; `whole` adds what the rows, the columns and the whole board look like."""

    def __init__(self, width, whole, used):
        super().__init__()
        self.a, self.b = (nn.Conv2d(width, width, 3, padding=1, bias=False) for _ in range(2))
        self.na, self.nb = nn.BatchNorm2d(width), nn.BatchNorm2d(width)
        self.whole = nn.Conv2d(3 * width, width, 1) if whole else None
        self.register_buffer('used', used, persistent=False)

    def forward(self, x):
        y = F.relu(self.na(self.a(x)))
        if self.whole is not None:
            u = self.used
            rows = (y * u).sum(3, keepdim=True) / u.sum(3, keepdim=True).clamp(min=1)
            cols = (y * u).sum(2, keepdim=True) / u.sum(2, keepdim=True).clamp(min=1)
            board = (y * u).sum((2, 3), keepdim=True) / u.sum()
            y = y + self.whole(torch.cat([rows.expand_as(y), cols.expand_as(y), board.expand_as(y)], 1))
        return F.relu(x + self.nb(self.b(y)))


class Grid(nn.Module):
    """packed or diagonal"""

    def __init__(self, width, blocks, diagonal):
        super().__init__()
        self.size = width, blocks
        shape = (7, 8) if diagonal else (8, 4)
        place = (ROW + COL - 1) // 2 * 8 + (ROW - COL + 7) // 2 if diagonal else torch.arange(32)
        used = torch.zeros(shape[0] * shape[1])
        used[place] = 1
        even = torch.zeros(shape[0] * shape[1])
        even[place] = (ROW % 2 == 0).float()
        height = torch.zeros(shape[0] * shape[1])
        height[place] = ROW / 7
        self.shape = shape
        self.register_buffer('place', place, persistent=False)
        self.register_buffer('fixed', torch.stack([used, even, height]).view(1, 3, *shape), persistent=False)
        self.first = nn.Sequential(nn.Conv2d(7, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        self.blocks = nn.Sequential(*(Mixing(width, i % 2 == 1, used.view(1, 1, *shape)) for i in range(blocks)))
        self.narrow = nn.Conv2d(width, 16, 1)
        self.last = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, boards, base):
        x = torch.zeros(len(boards), 4, self.shape[0] * self.shape[1], device=boards.device)
        x[:, :, self.place] = planes(boards)
        x = torch.cat([x.view(-1, 4, *self.shape), self.fixed.expand(len(boards), -1, -1, -1)], 1)
        x = F.relu(self.narrow(self.blocks(self.first(x)))).flatten(2)[:, :, self.place]
        return base[:, None] + self.last(x.flatten(1))


class Look(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.pair = nn.Parameter(torch.zeros(1, heads, 32, 32))
        self.think = nn.Sequential(nn.Linear(width, 3 * width), nn.GELU(), nn.Linear(3 * width, width))

    def forward(self, x):
        n, s, w = x.shape
        q, k, v = self.q(self.n1(x)).view(n, s, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.pair.to(q.dtype))
        x = x + self.out(y.transpose(1, 2).reshape(n, s, w))
        return x + self.think(self.n2(x))


class Looking(nn.Module):
    def __init__(self, width, blocks, heads=8):
        super().__init__()
        self.size = width, blocks
        self.piece = nn.Parameter(torch.randn(5, 32, width) * 0.02)  # what stands on each square
        self.blocks = nn.Sequential(*(Look(width, heads) for _ in range(blocks)))
        self.norm = nn.LayerNorm(width)
        self.narrow = nn.Linear(width, 16)
        self.last = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 2))
        self.register_buffer('squares', torch.arange(32), persistent=False)

    def forward(self, boards, base):
        x = self.piece[boards.long() + 2, self.squares]
        return base[:, None] + self.last(F.relu(self.narrow(self.norm(self.blocks(x)))).flatten(1))


DESIGNS = {
    'square 96x8': lambda: Teacher(96, 8),
    'square 128x8': lambda: Teacher(128, 8),
    'packed 144x10': lambda: Grid(144, 10, False),
    'diagonal 96x8': lambda: Grid(96, 8, True),
    'looking 192x6': lambda: Looking(192, 6),
}


def fit(net, data, minutes, batch=4096, rate=2e-3, decay=1e-3):
    """Train by the clock: warm up, then fade out. Returns positions per second."""
    boards, base, value, outcome, held = data
    rows = torch.nonzero(~held)[:, 0]
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=decay, fused=True)
    begun, seen = time.time(), 0
    while True:
        for r in rows[torch.randint(len(rows), (batch * 500,), device=rows.device)].split(batch):
            done = (time.time() - begun) / (60 * minutes)
            if done >= 1:
                return seen / (time.time() - begun)
            for g in opt.param_groups:
                g['lr'] = rate * min(1, seen / 2e6 + 0.05) * (0.5 * (1 + np.cos(np.pi * done)) + 0.01)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = net(boards[r], base[r])
            loss = F.binary_cross_entropy_with_logits(z.float(), torch.stack([value[r], outcome[r]], 1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            seen += len(r)


def rate_of(name):
    return 6e-4 if name.startswith('looking') else 2e-3


def winner(log):
    """The design with the lowest target loss in the output of a comparison."""
    with open(log, encoding='utf-8') as f:
        found = [(float(line.rsplit(' ', 1)[1]), name) for line in f for name in DESIGNS if line.startswith(name) and 'target loss' in line]
    return min(found)[1]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--minutes', type=float, default=7)
    ap.add_argument('--only', nargs='*', help='compare only these')
    ap.add_argument('--best-of', metavar='LOG', help='train the design that won this comparison, and save it in --out')
    ap.add_argument('--start', metavar='FILE', help='continue from this teacher at half the rate')
    ap.add_argument('--out')
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    data = load_data('cuda')
    test = torch.nonzero(data[4])[:, 0]
    said = "outcome loss %.4f, error against search %.4f, target loss %.4f"
    if a.out:
        name = torch.load(a.start, weights_only=True)['design'] if a.start else winner(a.best_of)
        torch.manual_seed(0)
        net = load(a.start, 'cuda') if a.start else DESIGNS[name]().cuda()
        print(f'{name}, {len(data[0]):,} positions', flush=True)
        if a.start:
            print('before: ' + said % measure(net, *data[:4], test), flush=True)
        fit(net, data, a.minutes, rate=rate_of(name) / (2 if a.start else 1))
        torch.save({'design': name, 'size': net.size, 'weights': net.state_dict()}, a.out)
        print('all held-out games: ' + said % measure(net, *data[:4], test), flush=True)
        raise SystemExit
    some = test[torch.randperm(len(test), device='cuda', generator=torch.Generator('cuda').manual_seed(1))[:200000]]
    for name, make in DESIGNS.items():
        if a.only and not any(name.startswith(o) for o in a.only):
            continue
        torch.manual_seed(0)
        net = make().cuda()
        speed = fit(net, data, a.minutes, rate=rate_of(name))
        print(f"{name:16} {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M weights, {speed:,.0f} positions/s: " + said % measure(net, *data[:4], some), flush=True)
        del net
        torch.cuda.empty_cache()
