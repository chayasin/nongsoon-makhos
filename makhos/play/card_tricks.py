"""
Finds positions with a trick on the graphics card, many thousands at once. It only proposes: makhos/play/forced.py has the last word.

    shots()    ทิ้งร่ม and shots: the same tree of offers and forced captures as makhos/play/cool.py, and the same beauty
    offers()   moves that give material for nothing at once: one of them may be a เซ่น
    search()   score of positions, all moves to a small depth and captures to their end, judged by the network
    propose()  all of it: positions where a trick is worth asking the engine

Trees are walked level by level. A level that grows beyond ROWS raises TooBig, and the caller takes fewer positions at once.
"""
import torch

from makhos.play import card
from makhos.play.cool import LIMIT, OFFERS, SLACK
from makhos.play.sacrifice import KING_VALUE

ROWS = 16_000_000  # positions of one tree
WIN = 20000
LINE = 24  # half-moves of forced captures
KEEP = 3  # moves of one position that may be asked about


class TooBig(Exception):
    pass


def split(work, b, *more, size=1 << 15):
    """work(b, *more) in pieces that fit; joins the results, each a tuple with the row in b first."""
    parts, todo = [], [(i, min(i + size, len(b[0]))) for i in range(0, len(b[0]), size)][::-1]
    while todo:
        low, high = todo.pop()
        try:
            row, *rest = work(card.take(b, slice(low, high)), *(x[low:high] for x in more))
            parts.append((row + low, *rest))
        except (TooBig, torch.cuda.OutOfMemoryError):
            if high - low == 1:
                continue
            middle = (low + high) // 2
            todo += [(middle, high), (low, middle)]
    return tuple(card.join(x) if isinstance(x[0], tuple) else torch.cat(x) for x in zip(*parts))


def _up(values, parent, children, best):
    """values with the best (or worst) of the children where there are any."""
    if not len(parent):
        return values
    return values.scatter_reduce(0, parent, children, 'amax' if best else 'amin', include_self=True)


def _threats(b, must):
    """Quiet moves of the rows that need not capture, after which the other side must: (parent, positions seen by the other side, from, to, new king)."""
    rows = (~must).nonzero().squeeze(1)
    row, out, src, to = card.quiet(card.take(b, rows))
    row, child = rows[row], card.turn(out)
    k = card.must_take(child).nonzero().squeeze(1)
    row, src, to = row[k], src[k], to[k]
    return row, card.take(child, k), src, to, card.count(out[2][k]) > card.count(b[2][row])


def shots(b, net, detail=False):
    """
    (position, positions after the move seen by the opponent, from, to, beauty) of the moves that start a trick, as cool.tricks says.
    detail: what is given and the biggest capture stand behind the point of the beauty, see given_and_big(); equal beauties are told apart by them.
    """
    must = card.must_take(b)
    n = torch.zeros_like(b[0]).scatter_add_(0, *(lambda r: (r, torch.ones_like(r)))(card.quiet(b)[0]))
    root, now, src, to, king = _threats(b, must | (n < 2))
    start = card.material(b)[root] + (KING_VALUE - 1) * king
    floor = net(b)[root] - SLACK
    values = _line(now, start, floor, net, detail)
    k = (values > 0).nonzero().squeeze(1)
    return root[k], card.take(now, k), src[k], to[k], values[k]


def given_and_big(beauty):
    behind = torch.round((beauty - torch.floor(beauty + 1e-6)) * 10000).long()
    return torch.div(behind, 100, rounding_mode='floor'), behind % 100


def _line(b, start, floor, net, detail=False):
    """cool._line for every position; the opponent moves first. -1000 where the tree is larger than its LIMIT."""
    move = torch.arange(len(start), device=start.device)
    zero = torch.zeros_like(start)
    given, big, at, caught, offers = zero, zero, zero - 1, zero.bool(), zero + OFFERS - 1
    size, levels, mine, total = torch.zeros_like(start), [], False, 0
    _, bit, _ = card._tables(start.device)
    while len(move) and len(levels) < LINE:
        size.scatter_add_(0, move, torch.ones_like(move))
        total += len(move)
        if total > ROWS:
            raise TooBig
        must = card.must_take(b)
        gain = card.material(b) * (1 if mine else -1) - start[move]
        looks = 2 * torch.clamp(big - 1, min=0) + given + 4 * caught
        if detail:
            looks = looks + given.double() / 100 + big.double() / 10000
        # what a finished line is worth
        worth = torch.where(gain < 0, -100 + gain, torch.where((given == 0) | ((big < 2) & ~caught), zero[:1], looks)).double()
        ask = (~must & (gain >= 0) & (given > 0)).nonzero().squeeze(1)
        if len(ask):
            score = net(card.take(b, ask)) * (1 if mine else -1)
            worth[ask] = torch.where(score < floor[move[ask]], -50.0, worth[ask])
        parts = []
        rows = must.nonzero().squeeze(1)
        if len(rows):
            row, out, src, to = card.captures(card.take(b, rows))
            row = rows[row]
            took = card.count(b[1][row]) - card.count(out[1])
            if mine:
                worth[rows] = -1000.0
                hit = (at[row] >= 0) & (out[1] & bit[at[row]] == 0)
                parts.append((row, *card.turn(out), given[row], torch.maximum(big[row], took), torch.where(hit, -1, at[row]), caught[row] | hit, offers[row]))
            else:
                worth[rows] = 1000.0
                stands = (at[row] >= 0) & (out[0] & out[2] & bit[31 - at[row]] != 0)
                new = card.count(out[0] & out[2]) > card.count(b[0][row] & b[2][row])
                king = torch.where(((at[row] >= 0) & ~stands) | ((at[row] < 0) & new), 31 - to, at[row])
                parts.append((row, *card.turn(out), given[row] + took, big[row], king, caught[row], offers[row]))
        # a side without a move
        free = (~must).nonzero().squeeze(1)
        stuck = free[_stuck(card.take(b, free))]
        worth[stuck] = -200.0 if mine else 5.0 + looks[stuck].double()
        if mine:
            row, child, _, _, _ = _threats(b, must | (offers == 0))
            if len(row):
                parts.append((row, *child, given[row], big[row], at[row], caught[row], offers[row] - 1))
        levels.append([worth, None, mine])
        mine = not mine
        if not parts:
            break
        parent, *b, given, big, at, caught, offers = (torch.cat(x) for x in zip(*parts))
        b, move = tuple(b), move[parent]
        small = size[move] <= LIMIT
        if not small.all():
            k = small.nonzero().squeeze(1)
            parent, move, given, big, at, caught, offers, b = parent[k], move[k], given[k], big[k], at[k], caught[k], offers[k], card.take(b, k)
        levels[-1][1] = parent
    for i in range(len(levels) - 2, -1, -1):
        worth, parent, ours = levels[i]
        levels[i][0] = _up(worth, parent, levels[i + 1][0], ours)
    result = levels[0][0] if levels else start.double()
    return torch.where(size > LIMIT, torch.full_like(result, -1000.0), result)


def _stuck(b):
    """Rows of b without a quiet move; asked only where there is no capture."""
    own, opp, kings = b
    empty, any_ = ~(own | opp) & card.FULL, torch.zeros_like(own)
    for d in range(4):
        any_ |= card.step(own if d in card.AHEAD else own & kings, d) & empty
    return (any_ == 0).nonzero().squeeze(1)


def offers(b):
    """(position, positions after the move seen by the opponent, from, to) of quiet moves that lose material by the forced captures alone,
    where another move does not."""
    must = card.must_take(b)
    root, now, src, to, king = _threats(b, must)
    start, net = card.material(b)[root], _plain(now)
    k = (net + (KING_VALUE - 1) * -king.long() < start).nonzero().squeeze(1)  # a new king that is taken at once was a man
    every = torch.zeros_like(b[0]).scatter_add_(0, *(lambda r: (r, torch.ones_like(r)))(card.quiet(b)[0]))
    losing = torch.zeros_like(b[0]).scatter_add_(0, root[k], torch.ones_like(k))
    k = k[(every > losing)[root[k]]]
    return root[k], card.take(now, k), src[k], to[k]


def _plain(b):
    """Material for the side that does not move, when both only play the best captures."""
    levels, sign = [], -1
    while len(b[0]) and len(levels) < LINE:
        must = card.must_take(b)
        worth = card.material(b) * sign
        rows = must.nonzero().squeeze(1)
        levels.append([worth, None])
        if not len(rows):
            break
        worth[rows] = sign * 1000 * -1
        row, out, _, _ = card.captures(card.take(b, rows))
        if len(row) > ROWS:
            raise TooBig
        levels[-1][1], b, sign = rows[row], card.turn(out), -sign
    for i in range(len(levels) - 2, -1, -1):
        levels[i][0] = _up(levels[i][0], levels[i][1], levels[i + 1][0], i % 2 == 1)
    return levels[0][0] if levels else b[0]


def search(b, net, depth):
    """Score for the side to move: every move for `depth` half-moves, then captures to their end. Captures do not count as depth."""
    levels, left, total = [], torch.full_like(b[0], depth), 0
    while len(b[0]):
        total += len(b[0])
        if total > ROWS:
            raise TooBig
        must = card.must_take(b)
        go = must if len(levels) > depth + LINE else must | (left > 0)
        worth = torch.full((len(b[0]),), -float(WIN) + len(levels), device=b[0].device)
        end = (~go).nonzero().squeeze(1)
        if len(end):
            last = card.take(b, end)
            value = net(last)
            value[_stuck(last)] = -float(WIN) + len(levels)
            worth[end] = value
        rows = go.nonzero().squeeze(1)
        levels.append([worth, None, None])
        if not len(rows):
            break
        row, out, _, _ = card.moves(card.take(b, rows), must[rows])
        row = rows[row]
        left, b = left[row] - (~must[row]).long(), card.turn(out)
        one, same = _once(b, left)
        levels[-1][1:], left, b = (row, same), left[one], card.take(b, one)
    for i in range(len(levels) - 2, -1, -1):
        worth, row, same = levels[i]
        levels[i][0] = _up(worth, row, -levels[i + 1][0][same], True)
    return levels[0][0]


def _once(b, more):
    """Equal positions only once: (rows to keep, for each row its place among them)."""
    key = b[0] * -0x61C8864680B583EB ^ (b[1] + (b[2] << 32)) * 0x5851F42D4C957F2D
    key = (key ^ key >> 29 ^ more * 0x9E3779B1) * 0x2545F4914F6CDD1D
    key, order = key.sort()
    new = torch.ones_like(key, dtype=torch.bool)
    new[1:] = key[1:] != key[:-1]
    same = torch.empty_like(order)
    same[order] = new.cumsum(0) - 1
    return order[new], same


def scores(b, net, depth, size=1 << 12):
    """search() for any number of positions; those too large for the card get nan."""
    result = torch.full((len(b[0]),), float('nan'), device=b[0].device)
    if len(result):
        row, value = split(lambda part: (torch.arange(len(part[0]), device=part[0].device), search(part, net, depth)), b, size=size)
        result[row] = value
    return result


# How much worse than the best move a trick may look on the card and still be asked about, in hundredths of a man. Chosen on 50,000
# positions that forced.py had looked at completely, see docs/lab-notes/34-tricks-on-the-graphics-card.md
FIRST, SECOND, SHOT = 70, 50, 40
LOWEST, HIGHEST = -60, 400  # the best move is neither lost nor has it won already
SHOT_LOWEST = 10  # a shot has to win


def moves_scored(b, net, depth):
    """(position, positions after the move seen by the opponent, from, to, score, how much worse than the best) of all moves without a capture."""
    row, out, src, to = card.quiet(b)
    child = card.turn(out)
    score = -scores(child, net, depth, (1 << 21) >> 3 * depth)
    best = torch.full((len(b[0]),), -1e9, device=score.device).scatter_reduce_(0, row, score, 'amax')
    return row, child, src, to, score, best[row] - score


def _key(row, src, to):
    return row * 1024 + src * 32 + to


def propose(b, net, sen=True, shot=True):
    """
    Rows of b worth asking the engine: (row, from, to, beauty, how much worse than the best on the card); beauty 0: it may be a เซ่น.
    Positions where the side to move has to capture, or has only one move, are never among them.
    """
    device = b[0].device
    must = card.must_take(b)
    n = torch.zeros_like(b[0]).scatter_add_(0, *(lambda r: (r, torch.ones_like(r)))(card.quiet(b)[0]))
    rows = (~must & (n >= 2) & (card.count(b[0] | b[1]) > 5)).nonzero().squeeze(1)
    if len(rows) and not sen:  # the tree of tricks is cheaper than scores for all
        rows = rows[(net(card.take(b, rows)) >= SHOT_LOWEST - 40)]
        found = split(lambda x: shots(x, net), card.take(b, rows), size=1 << 14) if len(rows) else None
        rows = rows[found[0].unique()] if found else rows[:0]
    empty = torch.zeros(0, dtype=torch.long, device=device)
    if not len(rows):
        return empty, empty, empty, empty.float(), empty.float()
    now, parts = card.take(b, rows), []
    row, child, src, to, score, gap = moves_scored(now, net, 1)
    best = torch.full((len(rows),), -1e9, device=device).scatter_reduce_(0, row, score, 'amax')
    if shot:
        k = (best >= SHOT_LOWEST).nonzero().squeeze(1)
        if len(k):
            r, _, s, t, beauty = split(lambda x: shots(x, net), card.take(now, k), size=1 << 14)
            order = _key(row, src, to).argsort()
            at = order[torch.searchsorted(_key(row, src, to)[order], _key(k[r], s, t))]
            good = gap[at] <= SHOT
            parts.append((k[r][good], s[good], t[good], beauty[good], gap[at][good]))
    if sen:
        able = (best > LOWEST) & (best < HIGHEST)
        r, _, s, t = split(offers, now, size=1 << 16)
        order = _key(row, src, to).argsort()
        at = order[torch.searchsorted(_key(row, src, to)[order], _key(r, s, t))]
        keep = able[r] & (gap[at] <= FIRST)
        r, s, t = r[keep], s[keep], t[keep]
        k = r.unique()
        if len(k):
            row, _, src, to, score, gap = moves_scored(card.take(now, k), net, 2)
            order = _key(row, src, to).argsort()
            at = order[torch.searchsorted(_key(row, src, to)[order], _key(torch.searchsorted(k, r), s, t))]
            keep = gap[at] <= SECOND
            parts.append((r[keep], s[keep], t[keep], torch.zeros_like(gap[at][keep]), gap[at][keep]))
    if not parts:
        return empty, empty, empty, empty.float(), empty.float()
    row, src, to, beauty, gap = (torch.cat(x) for x in zip(*parts))
    return rows[row], src, to, beauty, gap


def grand(b, net, given=3, big=3, gap=60):
    """
    Moves that start a forced trick in which we give at least `given` pieces and then take `big` or more in one move, whatever the opponent
    takes, and that a shallow search does not find much worse than the best move: (row, from, to, beauty, given, biggest capture).
    """
    rows = (card.count(b[0] | b[1]) > 5).nonzero().squeeze(1)
    rows = rows[(card.count(b[1])[rows] > big) & (card.count(b[0])[rows] > given) & ~card.must_take(card.take(b, rows))]
    nothing = (rows[:0],) * 6
    if not len(rows):
        return nothing
    found = split(lambda x: shots(x, net, True), card.take(b, rows), size=1 << 14)
    row, _, src, to, beauty = found
    n, most = given_and_big(beauty)
    k = ((n >= given) & (most >= big)).nonzero().squeeze(1)
    if not len(k):
        return nothing
    row, src, to, beauty, n, most = row[k], src[k], to[k], beauty[k], n[k], most[k]
    some = row.unique()
    r, _, s, t, _, behind = moves_scored(card.take(b, rows[some]), net, 1)
    order = _key(r, s, t).argsort()
    at = order[torch.searchsorted(_key(r, s, t)[order], _key(torch.searchsorted(some, row), src, to))]
    k = (behind[at] <= gap).nonzero().squeeze(1)
    return rows[row[k]], src[k], to[k], torch.floor(beauty[k] + 1e-6), n[k], most[k]
