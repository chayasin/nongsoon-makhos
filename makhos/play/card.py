"""
The rules and the network on the graphics card, for millions of positions at once.

A set of positions is three numbers for each: own, opp, kings, with bit s for square s of the 32-vector in makhos/engine/tablebase.py,
seen by the side to move. The rules are those of tablebase.generate, tests/test_card.py compares them. All positions of a set are
worked on together, so a tree is walked level by level: first all moves down, then all values up.
"""
import numpy as np
import torch

from makhos.engine import tablebase as tb

FULL = 0xFFFFFFFF
AHEAD = (0, 1)  # directions of a man; 2 and 3 go back, 3 - d is the opposite of d


def _next(s, d):
    return int(tb._sq(s // 4 + int(tb.DR[d]), int(tb._col(s)) + int(tb.DC[d])))


NEXT = np.array([[_next(s, d) for s in range(32)] + [-1] for d in range(4)])


def _shifts(d):
    """[(mask, shift)]: a step in this direction moves the squares of `mask` by `shift` bits."""
    by = {}
    for s in range(32):
        if NEXT[d][s] >= 0:
            by[NEXT[d][s] - s] = by.get(NEXT[d][s] - s, 0) | 1 << s
    return [(mask, int(by_)) for by_, mask in by.items()]


SHIFTS = [_shifts(d) for d in range(4)]


def step(x, d):
    """All pieces of x one square further; those that leave the board are gone."""
    parts = [((x & m) << k) if k > 0 else ((x & m) >> -k) for m, k in SHIFTS[d]]
    return parts[0] | parts[1]


def reverse(x):
    for k, m in ((1, 0x55555555), (2, 0x33333333), (4, 0x0F0F0F0F), (8, 0x00FF00FF), (16, 0x0000FFFF)):
        x = ((x >> k) & m) | ((x & m) << k)
    return x


def turn(b):
    """The same positions seen by the other side."""
    return reverse(b[1]), reverse(b[0]), reverse(b[2])


def take(b, index):
    return tuple(x[index] for x in b)


def join(sets):
    return tuple(torch.cat(x) for x in zip(*sets))


def load(boards, device='cuda'):
    boards, bits = np.asarray(boards).reshape(-1, 32), 1 << np.arange(32, dtype=np.int64)
    return tuple(torch.from_numpy((x * bits).sum(1)).to(device) for x in (boards > 0, boards < 0, abs(boards) == 2))


def unload(b):
    own, opp, kings = (x.cpu().numpy()[:, None] >> np.arange(32) & 1 for x in b)
    return ((own - opp) * (1 + kings)).astype(np.int8)


def count(x):
    """Bits set."""
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    return (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101 >> 24) & 0xFF


def material(b, king=3):
    """In men, for the side to move."""
    own, opp, kings = b
    return count(own) - count(opp) + (king - 1) * (count(own & kings) - count(opp & kings))


def bits(masks):
    """(row, column, square) of every bit set in masks (rows x columns). Few questions to the card: each waits for all work before it."""
    at = masks.reshape(-1).nonzero().squeeze(1)
    squares = torch.arange(32, device=masks.device, dtype=torch.int32)
    parts = []
    for some in at.split(1 << 21):
        k, square = (masks.reshape(-1)[some].to(torch.int32)[:, None] >> squares & 1).to(torch.bool).nonzero(as_tuple=True)
        parts.append((some[k], square))
    at, square = (torch.cat(x) for x in zip(*parts))
    return torch.div(at, masks.shape[1], rounding_mode='floor'), at % masks.shape[1], square


def _tables(device):
    if device not in _tables.kept:
        far = np.full((4, 9, 33), 32)
        far[:, 0, :32] = np.arange(32)
        for d in range(4):
            for k in range(1, 9):
                far[d, k, :32] = [NEXT[d][s] if s < 32 and NEXT[d][s] >= 0 else 32 for s in far[d, k - 1, :32]]
        rays = [[sum(1 << far[d, k, s] for k in range(1, 9) if far[d, k, s] < 32) for s in range(33)] for d in range(4)]
        _tables.kept[device] = torch.from_numpy(far).to(device), torch.tensor([1 << s for s in range(32)] + [0], device=device), torch.tensor(rays, device=device)
    return _tables.kept[device]


_tables.kept = {}


def _kings(b):
    """Rows where the side to move has a king, or None."""
    rows = (b[0] & b[2]).nonzero().squeeze(1)
    return rows if len(rows) else None


def must_take(b):
    """Whether the side to move has to capture."""
    own, opp, kings = b
    empty, men = ~(own | opp) & FULL, own & ~kings
    must = torch.zeros_like(own)
    for d in AHEAD:
        must |= men & step(opp & step(empty, 3 - d), 3 - d)
    rows = _kings(b)
    if rows is not None:
        own, opp, kings, empty = own[rows], opp[rows], kings[rows], empty[rows]
        found = torch.zeros_like(own)
        for d in range(4):
            x = own & kings
            for _ in range(6):
                x = step(x, d)
                found |= step(x & opp, d) & empty
                x = x & empty
        must[rows] |= found
    return must != 0


def quiet(b):
    """(parent, positions after the move still seen by the mover, from, to) for all moves without a capture."""
    own, opp, kings = b
    far, bit, rays = _tables(own.device)
    empty, men = ~(own | opp) & FULL, own & ~kings
    row, d, to = bits(torch.stack([step(men, d) & empty for d in AHEAD], 1))
    src = far[3 - d, 1, to]
    parts = [(row, src, to, (to < 4).long())]
    rows = _kings(b)
    if rows is not None:
        k, _, at = bits((own[rows] & kings[rows])[:, None])
        k = rows[k]
        occupied, reach = own[k] | opp[k], []
        for d in range(4):
            stop = _nearest(rays[d, at] & occupied, d)
            reach.append(rays[d, at] & ~(rays[d, stop] | bit[stop]))
        row, _, to = bits((reach[0] | reach[1] | reach[2] | reach[3])[:, None])
        parts.append((k[row], at[row], to, torch.ones_like(to)))
    row, src, to, king = (torch.cat(x) for x in zip(*parts))
    a, z = bit[src], bit[to]
    return row, (own[row] ^ a ^ z, opp[row], (kings[row] & ~a) | z * king), src, to


def _nearest(x, d):
    """Square of the first piece of x, a part of one ray in direction d; 32 if there is none."""
    one = x & -x if d >= 2 else x
    return torch.where(x == 0, 32, torch.frexp(one.double())[1].long() - 1)


def captures(b):
    """The same for all captures, each played to its end. Two ways to the same position count twice, as in tablebase.generate."""
    own, opp, kings = b
    far, bit, rays = _tables(own.device)
    empty, men = ~(own | opp) & FULL, own & ~kings
    able = torch.zeros_like(own)
    for d in AHEAD:
        able |= men & step(opp & step(empty, 3 - d), 3 - d)
    row, king, src = bits(torch.stack([able, own & kings], 1))
    at, z = src, ~bit[src]
    own, opp, kings = own[row] & z, opp[row], kings[row] & z  # without the piece that moves
    ended, first = [], True
    while len(row):
        occupied, more = own | opp, []
        stop = torch.ones_like(row, dtype=torch.bool)
        fly = king.nonzero().squeeze(1)
        walk = ((king == 0) & (at >= 4)).nonzero().squeeze(1)  # becoming a king ends the turn
        for rows, ways in ((walk, AHEAD), (fly, range(4))):
            if not len(rows):
                continue
            here, full, enemy = at[rows], occupied[rows], opp[rows]
            for d in ways:
                x = far[d, 1, here] if ways is AHEAD else _nearest(rays[d, here] & full, d)
                land = far[d, 1, x]
                can = (enemy & bit[x] != 0) & (land < 32) & (full & bit[land] == 0)
                stop[rows] &= ~can
                more.append((rows, x, land, can))
        k = stop.nonzero().squeeze(1)
        if not first:
            z = bit[at[k]]
            ended.append((row[k], src[k], at[k], own[k] | z, opp[k], kings[k] | z * (king[k] | (at[k] < 4))))
        if not more:
            break
        k, x, land, can = (torch.cat(x) for x in zip(*more))
        can = can.nonzero().squeeze(1)
        k, hit = k[can], ~bit[x[can]]
        row, src, at, king, own, opp, kings, first = row[k], src[k], land[can], king[k], own[k], opp[k] & hit, kings[k] & hit, False
    if not ended:
        return row, (own, opp, kings), src, at
    row, src, at, own, opp, kings = (torch.cat(x) for x in zip(*ended))
    return row, (own, opp, kings), src, at


def moves(b, must=None):
    """All legal moves of all positions: (parent, positions still seen by the mover, from, to)."""
    must = must_take(b) if must is None else must
    yes, no = must.nonzero().squeeze(1), (~must).nonzero().squeeze(1)
    parts = []
    for rows, make in ((yes, captures), (no, quiet)):
        if len(rows):
            row, out, src, to = make(take(b, rows))
            parts.append((rows[row], *out, src, to))
    row, own, opp, kings, src, to = (torch.cat(x) for x in zip(*parts))
    return row, (own, opp, kings), src, to


class Net:
    """evaluate() of makhos/engine/alphabeta.py, for many positions."""

    def __init__(self, weights, net, device='cuda'):
        self.table = torch.from_numpy(np.asarray(weights, np.float32).reshape(2, 64)).to(device)
        self.w1, self.b1, self.w2, self.b2, self.w3 = (torch.from_numpy(np.ascontiguousarray(x, np.float32)).to(device) for x in net)
        self.squares = torch.arange(32, device=device, dtype=torch.int32)

    def _rows(self, b):
        own, opp, kings = b
        masks = torch.stack([own & ~kings, own & kings, opp & ~kings, opp & kings], 1).to(torch.int32)
        return (masks[:, :, None] >> self.squares & 1).to(torch.float32).view(-1, 128)

    def __call__(self, b, chunk=1 << 16):
        return torch.cat([self._some(take(b, slice(i, i + chunk))) for i in range(0, len(b[0]), chunk)]) if len(b[0]) else b[0].float()

    def _some(self, b):
        x = self._rows(b)
        pieces = x.sum(1)
        theirs = torch.cat([x[:, 64:96].flip(1), x[:, 96:].flip(1)], 1)
        full, empty = ((x[:, :64] - theirs) @ self.table[k] for k in (0, 1))
        score = torch.round((full * pieces + empty * (16 - pieces)) / 16)
        if not len(self.b1):
            return score
        a = torch.clamp(x @ self.w1 + self.b1, 0, 1)
        experts = len(self.b2) // 16
        y = torch.clamp(a @ self.w2.T + self.b2, min=0) * self.w3
        y = y.view(-1, experts, 16).sum(2)
        if experts > 1:
            phase = (pieces > 7).long() + (pieces > 9) + (pieces > 12)
            y = y.gather(1, (phase + 4 * (experts == 8) * (b[2] != 0))[:, None])
        return score + torch.round(100 * y[:, 0])
