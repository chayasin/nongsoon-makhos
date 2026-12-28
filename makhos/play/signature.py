"""
What a trick is, apart from the board it stands on, so that the same trick can be found again elsewhere.

The forced line of a trick: our offer, the captures it forces, further offers that must be taken, the final blow. It is worked out from
material alone (no network), so it is the same for everybody's games. Four names for it, each a number, from fine to coarse:

    in place   the squares of all pieces that move or are taken, and every step
    pattern    the same, wherever it stands: shifted, and seen in a mirror. The board itself has no mirror image (dark squares become light
               ones), but a pattern that leaves a column free has
               Crowning is not in it: a line that ends in a crown and the same line one row lower, without one, share this name
    idea       no squares at all: for each step who moves, a man or a king, the directions of the captures and so their number, crowned or not,
               and how it hangs together: which earlier step the mover and each captured piece moved in last ("takes the piece that captured in step 2")
    theme      the idea without directions, only how many are taken

Not in the names: pieces that only stand in the way or guard something. So two tricks that differ in these count as one, which makes "new" rarer.
A เซ่น has no forced line that ends well, so it is not among these: offer() names what it gives, which is all that is forced.
"""
import numba as nb
import numpy as np

from makhos.engine import tablebase as tb
from makhos.play.cool import _count, _crowned, _turn
from makhos.play.sacrifice import KING_VALUE

STEPS = 14  # half-moves of one line, buffers
OFFERS = 4  # offers in it, the first one included
LIMIT = 4000  # positions looked at for one move
WON = 100  # men that a finished game is worth
NONE = -10 ** 9
KIND = {0: 'shot', 1: 'rom'}  # rom: ทิ้งร่ม, the piece taken back is a king they have just made

_outs, _acts = np.zeros((STEPS + 2, tb.MAX_MOVES, 32), np.int8), np.zeros((STEPS + 2, tb.MAX_MOVES), np.int64)
_lines, _moves, _sizes = np.zeros((STEPS + 2, STEPS + 2, 32), np.int8), np.zeros((STEPS + 2, STEPS + 2), np.int64), np.zeros(STEPS + 2, np.int64)


@nb.njit
def _can_take(board):
    """Whether the side to move has to capture. Much faster than making the moves."""
    for s in range(32):
        if board[s] <= 0:
            continue
        for d in range(2 if board[s] == 1 else 4):
            r, c = s // 4 + tb.DR[d], tb._col(s) + tb.DC[d]
            t = tb._sq(r, c)
            while board[s] == 2 and t >= 0 and board[t] == 0:
                r += tb.DR[d]
                c += tb.DC[d]
                t = tb._sq(r, c)
            if t >= 0 and board[t] < 0:
                land = tb._sq(r + tb.DR[d], c + tb.DC[d])
                if land >= 0 and board[land] == 0:
                    return True
    return False


@nb.njit
def _quiet(board, out, acts, least):
    """Moves without a capture, in the order of tablebase.generate; stops once there are `least`."""
    n = 0
    for s in range(32):
        if board[s] <= 0:
            continue
        for d in range(2 if board[s] == 1 else 4):
            r, c = s // 4 + tb.DR[d], tb._col(s) + tb.DC[d]
            t = tb._sq(r, c)
            while t >= 0 and board[t] == 0:
                out[n] = board
                out[n, s] = 0
                out[n, t] = 2 if board[s] == 1 and r == 0 else board[s]
                acts[n] = s * 32 + t
                n += 1
                if n == least:
                    return n
                if board[s] == 1:
                    break
                r += tb.DR[d]
                c += tb.DC[d]
                t = tb._sq(r, c)
    return n


@nb.njit
def _mix(h, x):
    h = (h ^ np.uint64(x)) * np.uint64(0x9E3779B97F4A7C15)
    return h ^ (h >> np.uint64(29))


@nb.njit
def _path(before, after, src, dst, king, last, mirrored):
    """
    The captures that turn `before` into `after`, as a number: 7 bits for each piece, direction, king or not, and the step it moved in last
    (0: not at all). Boards in our view, `src` and `dst` too. If several ways lead there, the smallest number; pieces that do not take part
    are looked through, so that they cannot change the name.
    0: nothing was taken.
    """
    left = 0
    for i in range(32):
        left += before[i] != 0 and after[i] == 0 and i != src
    if left == 0:
        return np.int64(0)
    best = np.int64(2 ** 62)
    stack, at, code, togo = np.empty((64, 32), np.int8), np.empty(64, np.int64), np.empty(64, np.int64), np.empty(64, np.int64)
    stack[0], at[0], code[0], togo[0] = before, src, 1, left
    stack[0, src] = 0
    for i in range(32):
        if after[i] != 0:
            stack[0, i] = 0
    if before[dst] != 0 and dst != src and (before[dst] > 0) != (before[src] > 0):
        stack[0, dst] = before[dst]
    top = 1
    cur = np.empty(32, np.int8)
    while top:
        top -= 1
        cur[:] = stack[top]
        s, c0, n = at[top], code[top], togo[top]
        if n == 0:
            if s == dst:
                best = min(best, c0)
            continue
        for d in range(0 if king or before[src] > 0 else 2, 4 if king or before[src] < 0 else 2):  # a man only takes forward
            r, c = s // 4 + tb.DR[d], tb._col(s) + tb.DC[d]
            t = tb._sq(r, c)
            while king and t >= 0 and cur[t] == 0:
                r += tb.DR[d]
                c += tb.DC[d]
                t = tb._sq(r, c)
            if t < 0 or cur[t] == 0:
                continue
            land = tb._sq(r + tb.DR[d], c + tb.DC[d])
            if land < 0 or cur[land] != 0:
                continue
            stack[top] = cur
            stack[top, t] = 0
            at[top], togo[top] = land, n - 1
            way = d ^ 1 if mirrored else d
            code[top] = c0 * 128 + way * 32 + (abs(cur[t]) == 2) * 16 + last[t]
            top += 1
    return best


@nb.njit
def _names(board, line, acts, n, first_mine, tokens):
    """
    (in place, pattern, idea, theme) of a line. board: before it, seen by its first mover; line[i]: after step i, seen by the mover of step i.
    first_mine: whether that is us. tokens[i]: the idea of step i as (ours, king, moved last in step, crowned, captures or direction, taken) for printing.
    """
    now, new, flipped = np.empty(32, np.int8), np.empty(32, np.int8), np.empty(32, np.int8)
    if first_mine:
        now[:] = board
    else:
        _turn(board, now)
    start = now.copy()
    last = np.zeros(32, np.int64)
    touched, steps = np.zeros(32, np.bool_), np.empty((n, 2), np.int64)
    gone = np.zeros((n, 32), np.bool_)
    ideas, theme, links = np.full(2, np.uint64(1469598103934665603)), np.uint64(14695981039), np.uint64(0)
    for i in range(n):
        ours = first_mine == (i % 2 == 0)
        src, dst = acts[i] // 32, acts[i] % 32
        if ours:
            new[:] = line[i]
        else:
            _turn(line[i], new)
            src, dst = 31 - src, 31 - dst
        king = abs(now[src]) == 2
        crowned = not king and abs(new[dst]) == 2
        took, links = 0, np.uint64(0)
        for s in range(32):
            if now[s] != 0 and new[s] == 0 and s != src:
                gone[i, s] = True
                took += 1
                links += _mix(np.uint64(5), last[s] * 2 + (abs(now[s]) == 2))  # a sum: in no order
                touched[s] |= last[s] == 0
        for x in (np.int64(ours), np.int64(king), last[src], np.int64(crowned), np.int64(took)):
            theme = _mix(theme, x)
        theme = _mix(theme, links)
        touched[src] |= last[src] == 0
        steps[i] = src, dst
        for mirrored in range(2):
            if took:
                how = _path(now, new, src, dst, king, last, mirrored == 1)
            else:
                r, c = dst // 4 - src // 4, tb._col(dst) - tb._col(src)
                how = np.int64((2 if r > 0 else 0) + ((c > 0) != (mirrored == 1)))
            h = ideas[mirrored]
            for x in (np.int64(ours), np.int64(king), last[src], np.int64(crowned), how, np.int64(took)):
                h = _mix(h, x)
            ideas[mirrored] = h
            if mirrored == 0:
                tokens[i, 0], tokens[i, 1], tokens[i, 2], tokens[i, 3], tokens[i, 4], tokens[i, 5] = ours, king, last[src], crowned, how, took
        for s in range(32):
            if gone[i, s]:
                last[s] = 0
        last[src] = 0
        last[dst] = i + 1
        now[:] = new
    # squares: touched pieces as they stood at first, then the steps
    low_r, low_c, high_c = 99, 99, -99
    for s in range(32):
        used = touched[s]
        for i in range(n):
            used |= steps[i, 0] == s or steps[i, 1] == s
        if used:
            low_r, low_c, high_c = min(low_r, s // 4), min(low_c, tb._col(s)), max(high_c, tb._col(s))
    names = np.full(3, np.uint64(1099511628211))
    for way in range(3):  # in place, shifted, mirrored and shifted
        total = np.uint64(0)
        for s in range(32):
            place = s if way == 0 else (s // 4 - low_r) * 16 + (tb._col(s) - low_c if way == 1 else high_c - tb._col(s))
            if touched[s]:
                total += _mix(_mix(np.uint64(77), place), start[s] + 5)
            for i in range(n):
                if gone[i, s]:
                    total += _mix(_mix(np.uint64(1000 + i), place), 9)
                if steps[i, 0] == s:
                    total += _mix(_mix(np.uint64(2000 + i), place), 9)
                if steps[i, 1] == s:
                    total += _mix(_mix(np.uint64(3000 + i), place), 9)
        names[way] = total
    return names[0], min(names[1], names[2]), min(ideas[0], ideas[1]), theme


@nb.njit
def _value(net, given, big, caught):
    """Material first, then how it looks."""
    return net * 1000 + 2 * max(0, big - 1) + given + 4 * caught


@nb.njit
def _keep(ply, i, outs, acts, lines, moves, sizes):
    """The line from here is now move i and the line after it."""
    lines[ply, 0], moves[ply, 0] = outs[ply, i], acts[ply, i]
    m = sizes[ply + 1]
    for j in range(m):
        lines[ply, j + 1], moves[ply, j + 1] = lines[ply + 1, j], moves[ply + 1, j]
    sizes[ply] = m + 1


@nb.njit
def _tie(board, mine, ply, i, outs, acts, lines, moves, sizes, tokens):
    """Whether move i is to be shown rather than the equally good line kept so far: the shorter one, then the smaller idea and pattern."""
    old = _names(board, lines[ply], moves[ply], sizes[ply], mine, tokens)
    before, n = (lines[ply].copy(), moves[ply].copy()), sizes[ply]
    _keep(ply, i, outs, acts, lines, moves, sizes)
    new = _names(board, lines[ply], moves[ply], sizes[ply], mine, tokens)
    better = sizes[ply] < n or sizes[ply] == n and (new[2] < old[2] or new[2] == old[2] and new[1] < old[1])
    if not better:
        lines[ply], moves[ply], sizes[ply] = before[0], before[1], n
    return better


@nb.njit
def _best(board, mine, start, given, big, king, caught, offers, alpha, beta, ply, outs, acts, left, lines, moves, sizes, tokens):
    """
    Best line in material for both sides, left in lines[ply]; its value for us. We may stop whenever we need not capture, or offer again.
    king: square, seen by us, of a king they made by capturing in this line, or -1.
    """
    left[0] -= 1
    sizes[ply] = 0
    theirs, material = _count(board)
    net = (material if mine else -material) - start
    if left[0] < 0 or ply >= STEPS:
        left[0] = -1
        return _value(net, given, big, caught)
    takes = _can_take(board)
    stop = not takes and (not mine or offers == 0)
    n = tb.generate(board, outs[ply], acts[ply]) if takes else _quiet(board, outs[ply], acts[ply], 1 if stop else tb.MAX_MOVES)
    if n == 0:
        return _value(net - WON if mine else net + WON, given, big, caught)
    child = np.empty(32, np.int8)
    if stop:
        return _value(net, given, big, caught)
    best = NONE if mine else -NONE
    if mine and not takes:
        best = _value(net, given, big, caught)
        alpha = max(alpha, best)
    for i in range(n):
        out = outs[ply, i]
        _turn(out, child)
        if mine:
            if not takes and not _can_take(child):
                continue
            took = theirs - _count(out)[0]
            hit = king >= 0 and out[king] == 0
            v = _best(child, False, start, given, max(big, took), -1 if hit else king, caught or hit, offers - (not takes), alpha, beta,
                      ply + 1, outs, acts, left, lines, moves, sizes, tokens)
            better, equal = v > best, v == best and sizes[ply] > 0
        else:
            now = king
            if king >= 0 and out[31 - king] != 2:
                now = 31 - acts[ply, i] % 32  # that king captures and moves on
            elif _crowned(board, out):
                now = 31 - acts[ply, i] % 32
            v = _best(child, True, start, given + theirs - _count(out)[0], big, now, caught, offers, alpha, beta,
                      ply + 1, outs, acts, left, lines, moves, sizes, tokens)
            better, equal = v < best, v == best
        if left[0] < 0:
            return best
        if better:
            best = v
            _keep(ply, i, outs, acts, lines, moves, sizes)
        elif equal and alpha <= v <= beta:
            _tie(board, mine, ply, i, outs, acts, lines, moves, sizes, tokens)
        if mine:
            alpha = max(alpha, best)
        else:
            beta = min(beta, best)
        if alpha > beta:  # not at a tie, so that the choice does not depend on the order of the moves
            break
    return best


@nb.njit
def _find(board, found, names, tokens, outs, acts, lines, moves, sizes, limit, only):
    """
    All tricks on the board: found[k] = (move, kind, steps, net, given, most taken at once, limit reached), names[k] as from _names.
    only: just this move, -1 for all. The line of the last one is left in lines[1], moves[1].
    """
    if _can_take(board):
        return 0
    n, start = _quiet(board, outs[0], acts[0], tb.MAX_MOVES), _count(board)[1]
    k, child, left = 0, np.empty(32, np.int8), np.zeros(1, np.int64)
    for i in range(n):
        if only >= 0 and i != only:
            continue
        _turn(outs[0, i], child)
        if not _can_take(child):
            continue
        crown = KING_VALUE - 1 if _crowned(board, outs[0, i]) else 0
        left[0] = limit
        v = _best(child, False, start + crown, 0, 0, -1, False, OFFERS - 1, 0, -NONE, 1, outs, acts, left, lines, moves, sizes, tokens)
        look = v % 1000
        if left[0] < 0:
            if k < len(found):
                found[k] = i, 0, 0, 0, 0, 0, 1
                names[k] = 0
                k += 1
            continue
        if v < 0:
            continue
        _keep(0, i, outs, acts, lines, moves, sizes)
        # count again along the line: the value holds only the sum
        given, big, caught, king, view = 0, 0, False, -1, board.copy()
        for j in range(sizes[0]):
            out = lines[0, j]
            took = _count(view)[0] - _count(out)[0]
            if j % 2:
                given += took
                if king >= 0 and out[31 - king] != 2 or _crowned(view, out):
                    king = 31 - moves[0, j] % 32
            else:
                big = max(big, took)
                if king >= 0 and out[king] == 0:
                    caught, king = True, -1
            _turn(out, view)
        if given == 0 or (big < 2 and not caught) or k >= len(found):
            continue
        a, b, c, d = _names(board, lines[0], moves[0], sizes[0], True, tokens)
        found[k] = i, int(caught), sizes[0], (v - look) // 1000 + crown, given, big, 0
        names[k, 0], names[k, 1], names[k, 2], names[k, 3] = a, b, c, d
        k += 1
    return k


def _sentence(tokens):
    """The idea in short: O ours, X theirs; M man, K king, with the step it moved in last; directions / and \\ seen from our side, up ^ or down v."""
    ways, words = ('^\\', '^/', 'v/', 'v\\'), []
    for ours, king, last, crowned, how, took in tokens:
        word = ('O' if ours else 'X') + ('K' if king else 'M') + (str(last) if last else '')
        if took:
            taken = []
            while how > 1:
                how, piece = divmod(how, 128)
                taken.append(ways[piece // 32] + ('K' if piece // 16 % 2 else 'm') + (str(piece % 16) if piece % 16 else ''))
            word += ' x ' + ' '.join(reversed(taken))
        else:
            word += ' - ' + ways[how]
        words.append(word + (' =K' if crowned else ''))
    return '; '.join(words)


def tricks(board, only=-1, limit=LIMIT):
    """
    [dict] of the tricks on the board, or only of the move with index `only` in moves(board): move, kind, names, and the line as
    (boards seen by each mover, actions). `cut`: the line was too long to finish.
    """
    board = np.ascontiguousarray(board, np.int8)
    count = tb.generate(board, _outs[0], _acts[0])
    result = []
    for i in range(count) if only < 0 else [only]:
        found, names, tokens = np.zeros((1, 7), np.int64), np.zeros((1, 4), np.uint64), np.zeros((STEPS + 2, 6), np.int64)
        if not _find(board, found, names, tokens, _outs, _acts, _lines, _moves, _sizes, limit, i):
            continue
        move, kind, n, net, given, big, cut = found[0].tolist()
        if cut:
            result.append(dict(move=move, cut=True))
            continue
        result.append(dict(move=move, kind=KIND[kind], net=net, given=given, big=big, cut=False, place=int(names[0, 0]), pattern=int(names[0, 1]),
                           idea=int(names[0, 2]), theme=int(names[0, 3]), says=_sentence(tokens[:n].tolist()), line=_lines[0, :n].copy(), acts=_moves[0, :n].copy()))
    return result
