import os
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from play.board import moves
from play.umbrella import find


def board(text):
    ch = {'.': 0, 'o': 1, 'O': 2, 'x': -1, 'X': -2}
    rows = text.split()
    return np.array([ch[rows[i // 4][(i % 4) * 2 + (i // 4 % 2 == 0)]] for i in range(32)], np.int8)


# (4,3)-(3,4) must be taken by (2,5), and (5,2) takes back: one for one
ONE_FOR_ONE = """
........
........
.....x..
........
...o....
..o.....
........
........
"""


def flat(found):
    return sorted((u.given, u.taken, u.net, u.crowned) for u in found.values())


def test_nothing_in_the_starting_position():
    assert find(board(".x.x.x.x x.x.x.x. ........ ........ ........ ........ .o.o.o.o o.o.o.o.")) == {}


def test_even_exchange_is_not_one():
    assert find(board(ONE_FOR_ONE)) == {}


def test_known_positions():
    # from self-play: give one, take two and reach a king; give one, take three
    a = np.array([0, -1, 0, 0, -1, 0, -1, -1, -1, 0, -1, 0, 0, 0, 0, 0, 0, 1, 1, -1, 0, 0, 1, 0, 0, 1, 1, 0, -2, 0, 1, 0], np.int8)
    b = np.array([-1, -1, -1, 0, 1, 0, 0, 0, 0, -1, -1, -1, 0, 0, 0, 0, 0, -1, -2, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1], np.int8)
    assert (1, 2, 5, True) in flat(find(a))
    assert (1, 3, 4, False) in flat(find(b))


def test_every_find_offers_a_piece_and_wins_material():
    rng = np.random.default_rng(0)
    for _ in range(300):
        b = np.zeros(32, np.int8)
        squares = rng.permutation(np.arange(4, 28))[:12]
        b[squares[:6]], b[squares[6:]] = 1, -1
        for i, u in find(b).items():
            out = moves(b)[0][i]
            replies, _ = moves(-out[::-1])
            assert (replies[0] < 0).sum() < (out > 0).sum()  # the opponent has to capture
            assert u.given >= 1 and u.taken >= 2 and u.net > 0


def test_predictor_favours_positions_with_real_chances():
    from play.umbrella import soon
    start = board(".x.x.x.x x.x.x.x. ........ ........ ........ ........ .o.o.o.o o.o.o.o.")
    p = soon(start)
    assert p.shape == (1, 2) and (0 < p).all() and (p < 0.2).all()
    assert np.allclose(soon(np.stack([start, start])), np.repeat(p, 2, 0))


def test_real_rom_crowns_the_opponent_and_takes_the_king():
    from play.umbrella import find_rom
    # live game: (7,2)-(6,1) is taken by (5,2), which becomes a king on (7,0); a second offer pulls it out and we take it
    b = board(".x.x.... ....x... .......x ........ ...o.o.. ..x..... .....o.. ..o.o...")
    outs, _ = moves(b)
    found = {i: r for i, r in find_rom(b).items()}
    i = next(i for i, out in enumerate(outs) if out[24] == 1 and out[29] == 0)  # the man now on (6,1), gone from (7,2)
    assert (found[i].given, found[i].taken, found[i].net) == (2, 2, 2)


def test_a_shot_without_a_new_king_is_not_a_rom():
    from play.umbrella import find_rom
    b = board("...x.... ..x...x. .x.....x o...o... ...o...x ..o.x... ........ ....o.o.")
    assert find(b) and not find_rom(b)


# From a live game: two sacrifices in a row, both forced, and then four pieces in one move. A spectator pointed it out.
GRAND_FINALE = "...O.... ........ .x...... x.x.x.x. .......x o.o.o... .......o ........"


def test_grand_finale_is_found_and_preferred():
    from engine import tablebase as tb
    from play.umbrella import find_grand
    ch, rows = {'.': 0, 'o': 1, 'O': 2, 'x': -1, 'X': -2}, GRAND_FINALE.split()
    board = np.array([ch[rows[i // 4][(i % 4) * 2 + (i // 4 % 2 == 0)]] for i in range(32)], np.int8)
    _, acts = moves(board)
    grand = {int(acts[i]): u for i, u in find_grand(board).items()}
    move = (5 * 4 + 2) * 32 + 4 * 4 + 1  # (5,4) to (4,3)
    assert grand[move].taken == 4 and grand[move].given == 2
    if os.path.exists(tb.TABLE_PATH):
        from engine.alphabeta import AlphaBeta
        from engine.makhos import P1, MakhosState
        from play.styles import choose
        full = [[0] * 8 for _ in range(8)]
        for i, v in enumerate(board):
            full[i // 4][(i % 4) * 2 + (i // 4 % 2 == 0)] = int(v)
        d = choose(MakhosState(full, P1), 'trickster', AlphaBeta(), 100000)
        assert d.action == move and d.reason == 'shot'
