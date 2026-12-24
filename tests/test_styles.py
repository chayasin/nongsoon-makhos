"""Play styles on hand-made positions, the search and the endgame table behind them, and the API."""
import os
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from engine import tablebase as tb
from engine.alphabeta import DECIDED, AlphaBeta, empty_net, hand_weights, hash_board
from engine.makhos import P1, P2, MakhosState
from play import sacrifice
from play.board import moves, play, previous_hashes, to_vector
from play.styles import STYLES, choose, get_style, win_chance
from rl_env.makhos_env import MakhosEnv

PIECES = {'.': 0, 'o': 1, 'O': 2, 'x': -1, 'X': -2}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def position(text, player=P1):
    """Board from 8 rows of 8 characters; o and O move up, x and X move down."""
    rows = text.split()
    assert [len(r) for r in rows] == [8] * 8
    assert all(ch == '.' for r, row in enumerate(rows) for c, ch in enumerate(row) if (r + c) % 2 == 0)
    return MakhosState([[PIECES[ch] for ch in row] for row in rows], player)


def flipped(state):
    """The same position with the colours swapped."""
    return MakhosState([[-p for p in row[::-1]] for row in state.board[::-1]], -state.current_player)


def act(src, dst):
    return (src[0] * 4 + src[1] // 2) * 32 + dst[0] * 4 + dst[1] // 2


# (5,2)-(4,3) is taken by (3,4); the man on (6,1) takes back
EXCHANGE = """
.x......
........
........
....x...
........
..o.....
.o......
o.......
"""
# the same offer with nobody to take back; the man on (7,6) can move instead
OFFER = """
.x......
........
........
....x...
........
..o.....
.......o
......o.
"""
# (6,3)-(5,2) gives material for a combination; a deep search proves that it wins, and nothing else comes close
WINNING_SHOT = """
.x.O.x..
x.......
...o....
..o.x...
........
........
...o....
X...o...
"""
# (5,4)-(4,3): the king must take both men and lands on (5,6), where (6,7) takes it
SHOT = """
...x....
........
.......x
........
.....o..
x...o...
...o...o
X.....o.
"""
# the king may go to (4,3), where (3,2) takes it for nothing
KING_OFFER = """
.x......
........
........
..x.....
........
o.......
.O......
........
"""


def analyse(state):
    """{action: Sacrifice}"""
    board = to_vector(state.board, state.current_player)
    return {int(moves(board)[1][i]): s for i, s in sacrifice.analyse(board).items()}


@pytest.mark.parametrize('swap', [False, True])
def test_detection(swap):
    view = flipped if swap else lambda s: s
    offer = act((5, 2), (4, 3))

    s = analyse(view(position(EXCHANGE)))[offer]
    assert (s.kind, s.real, s.line.given, s.line.won) == ('exchange', False, 1, 1)

    s = analyse(view(position(OFFER)))[offer]
    assert (s.kind, s.beautiful, s.line.men_given, s.line.won) == ('sacrifice', False, 1, 0)

    s = analyse(view(position(SHOT)))[act((5, 4), (4, 3))]
    assert (s.kind, s.beautiful, s.line.men_given, s.line.kings_won, s.line.deepest) == ('combination', True, 2, 1, 2)


def test_king_offer_is_a_king_sacrifice():
    found = analyse(position(KING_OFFER))
    kings = [s for s in found.values() if s.line.kings_given]
    assert kings and all(s.kind == 'sacrifice' and s.beautiful and s.line.king_down for s in kings)


def test_unavoidable_loss_is_not_a_sacrifice():
    # both moves of the only man lose it
    state = position("""
.......x
........
.x.x....
........
...o....
........
........
........""")
    found = analyse(state)
    assert len(found) == 2 and all(s.kind == 'loss' and not s.real for s in found.values())


needs_table = pytest.mark.skipif(not os.path.exists(tb.TABLE_PATH), reason="tablebase not built")


@pytest.fixture(scope='module')
def engine():
    return AlphaBeta(weights=hand_weights(), net=empty_net())  # fixed, so a better evaluation does not move the test positions


# (5,0)-(4,1) gives a man away and stays clearly better, but is not the best move
CHEAP = """
.x.x....
..x.....
.......o
..x.x...
........
o.o.....
........
..o.o.o.
"""
# far ahead: a king can be thrown in on (4,5) and the game is still won
AHEAD = """
.x......
........
........
....x...
........
..o.....
.......o
O.O...o.
"""


@needs_table
@pytest.mark.parametrize('swap', [False, True])
def test_shot_is_played(engine, swap):
    state = flipped(position(WINNING_SHOT)) if swap else position(WINNING_SHOT)
    for style in ('annoying', 'trickster'):
        d = choose(state, style, engine, 20000)
        assert (d.action, d.reason) == (act((6, 3), (5, 2)), 'combination')
        assert d.summary()['sacrifice']['beautiful']


@needs_table
def test_only_annoying_gives_a_man_for_a_little_less(engine):
    state = position(CHEAP)
    d = choose(state, 'annoying', engine, 20000)
    assert d.move == [(5, 0), (4, 1)] and d.reason == 'sacrifice' and d.drop > 0
    assert win_chance(d.score + d.drop) - win_chance(d.score) <= STYLES['annoying'].max_drop
    for style in (get_style('annoying', max_drop=0.0), 'trickster', 'master'):
        d = choose(state, style, engine, 20000)
        assert d.reason == 'strongest' and d.drop == 0


@needs_table
def test_trickster_throws_in_a_king_only_when_the_win_stays_proven(engine):
    state = position(AHEAD)
    d = choose(state, 'trickster', engine, 20000)
    assert d.sacrifice.line.king_down and d.score > DECIDED
    assert not choose(state, 'master', engine, 20000).sacrifice.real


@needs_table
@pytest.mark.parametrize('board', [OFFER, KING_OFFER])
def test_unsound_sacrifices_are_refused(engine, board):
    # both positions are proven wins, and every sacrifice in them loses
    assert any(s.real for s in analyse(position(board)).values())
    for style in STYLES:
        d = choose(position(board), style, engine, 20000)
        assert d.score > DECIDED and not (d.sacrifice and d.sacrifice.real)


@needs_table
def test_explorer_plays_sound_unusual_moves(engine):
    state = MakhosState()
    _, acts = moves(to_vector(state.board, P1))
    logits = np.zeros(1024)
    logits[acts[0]] = 5
    d = choose(state, 'explorer', engine, 5000, usual=lambda board: logits)
    assert d.reason == 'unusual' and d.action != acts[0] and d.drop <= STYLES['explorer'].max_margin
    # the usual move is the only good one here
    state = position(WINNING_SHOT)
    logits = np.zeros(1024)
    logits[act((6, 3), (5, 2))] = 5
    d = choose(state, 'explorer', engine, 20000, usual=lambda board: logits)
    assert d.reason == 'strongest' and d.move == [(6, 3), (5, 2)]


@needs_table
def test_very_few_nodes_still_give_a_real_score(engine):
    d = choose(MakhosState(), 'annoying', engine, 1)
    assert d.depth > 0


class FixedScores:
    """Engine stand-in: two capture paths with the same action, the second much better."""
    def reset(self):
        pass

    def search(self, board, **_):
        return int(moves(board)[1][0]), 0, 5, 1

    def analyse(self, board, **_):
        acts = moves(board)[1]
        return acts, np.arange(len(acts)) * 100, 5, 1


@pytest.mark.parametrize('swap', [False, True])
def test_capture_paths_with_the_same_action(swap):
    # (6,3) can reach (2,3) round either side
    state = position("""
.x......
........
........
..x.x...
........
..x.x...
...o....
........""")
    state = flipped(state) if swap else state
    outs, acts = moves(to_vector(state.board, state.current_player))
    assert len(outs) == 2 and acts[0] == acts[1]
    d = choose(state, 'master', FixedScores())
    assert d.score == 100
    assert np.array_equal(to_vector(d.state.board, state.current_player), outs[1])


def test_moves_match_the_engine():
    rng = np.random.default_rng(0)
    for _ in range(20):
        state = MakhosState()
        for _ in range(80):
            if state.is_game_over()[0]:
                break
            outs, _ = moves(to_vector(state.board, state.current_player))
            legal = state.get_legal_moves()
            assert len(legal) == len(outs)
            i = int(rng.integers(len(outs)))
            move, new = play(state, outs[i])
            assert move in legal and np.array_equal(to_vector(new.board, state.current_player), outs[i])
            state = new


def test_previous_positions_keep_the_side_to_move():
    state = position("""
.X......
........
........
........
........
........
........
..O.O...""")
    state.state_history = {}
    start = state.clone()
    seen = [hash_board(to_vector(state.board, state.current_player))]
    for move in ([(7, 2), (6, 1)], [(0, 1), (1, 0)], [(7, 4), (6, 3)]):
        state.make_move(move)
        seen.append(hash_board(to_vector(state.board, state.current_player)))
    # the starting position was cleared above, so it is not part of the history
    assert start.state_history == {}
    assert [h for h in previous_hashes(state) if h] == seen[1:-1]
    # entries at distance 1, 3, ... belong to the opponent
    assert previous_hashes(state)[-1] == seen[-2] and previous_hashes(state)[-2] == seen[-3]


@needs_table
@pytest.mark.parametrize('style', list(STYLES))
def test_won_endgames_are_won_as_fast_as_possible(engine, style):
    table, rng = tb.load(), np.random.default_rng(1)
    played = 0
    while played < 25:
        vec = np.zeros(32, np.int8)
        vec[rng.choice(32, 4, replace=False)] = rng.choice([1, 2, -1, -2], 4)
        if tb.probe(table, vec) != 1:
            continue
        plies = int(table[tb.index_of(vec, False)])
        if plies >= 50:
            continue  # the draw counter could interfere
        played += 1
        state = position('\n'.join(['........'] * 8))
        for i, p in enumerate(vec):
            r, c = MakhosEnv.idx_to_coord(None, i)
            state.board[r][c] = int(p)
        slack = 0 if style in ('master', 'explorer') else 150  # the others may take detours for a sacrifice, but must still win
        for _ in range(plies + slack):
            if state.is_game_over()[0]:
                break
            # the defence always holds out as long as possible
            state = choose(state, style if state.current_player == P1 else 'master', engine, 5000).state
        assert state.is_game_over() == (True, P1)


CHECKPOINT = os.path.join(ROOT, 'models', 'makhos_iter_162.pt')


@needs_table
@pytest.mark.skipif(not os.path.exists(CHECKPOINT), reason="no checkpoint")
def test_api():
    from fastapi.testclient import TestClient

    from api.main import app
    with TestClient(app) as client:
        assert [s['name'] for s in client.get('/styles').json()] == list(STYLES)
        client.get('/reset')
        old = {'model_name': os.path.basename(CHECKPOINT), 'num_simulations': 10}
        state = client.post('/ai-move', json=old).json()
        assert state['current_player'] == P2 and 'ai' not in state
        for style in STYLES:
            player = state['current_player']
            state = client.post('/ai-move', json={'style': style, 'nodes': 2000}).json()
            assert state['current_player'] == -player and state['ai']['style'] == style
        assert client.post('/ai-move', json={**old, 'style': 'nobody'}).status_code == 422
        assert client.post('/ai-move', json={'style': 'master', 'nodes': 0}).status_code == 422


def test_openings_vary_without_losing_strength():
    """Master does not always open the same way, and never gives up more than its variety limit."""
    import random
    from engine.makhos import MakhosState
    deep, lines = AlphaBeta(), set()
    for seed in range(8):
        state, rng, line = MakhosState(), random.Random(seed), []
        for _ in range(6):
            d = choose(state, 'master', deep, nodes=2000, rng=rng)
            assert d.drop <= get_style('master').variety
            line.append(d.action)
            state = d.state
        lines.add(tuple(line))
    assert len(lines) >= 4
