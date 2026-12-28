import os
import random
import shutil

import numpy as np
import pytest

from makhos.engine import rust, tablebase as tb, tablebase6 as tb6
from makhos.engine.alphabeta import BEST_NET, WIN
from makhos.engine.rules import MakhosState
from makhos.learn import fast
from makhos.play.board import to_vector
from makhos.play.styles import STYLES, choose
from tests.test_experts import boards, network

pytestmark = pytest.mark.skipif(not (rust.native_engine() and os.path.exists(tb.TABLE_PATH)), reason='needs the native engine: ' + rust.BUILD)
BUILT = os.path.join(rust.ROOT, 'engine', 'target', 'simd', 'wasm32-unknown-unknown', 'release', 'makhos_engine.wasm')
needs_built = pytest.mark.skipif(not (shutil.which('node') and os.path.exists(BUILT) and os.path.exists(rust.SMALL_TABLE)), reason='needs node, the small endgame table and the browser engine of the same source: engine/build.sh')
needs_six = pytest.mark.skipif(not rust.six_pieces(), reason='needs the 6-piece table: python -m makhos.engine.tablebase6')
OUTS, ACTS = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)


class Earlier(list):
    """Earlier positions as previous_hashes gives them: the engine only takes the boards."""
    def __init__(self, found):
        super().__init__([1] * len(found))
        self.boards = np.array(found, np.int8).reshape(-1, 32)


def positions(games=12, seed=4):
    """(board, earlier boards) from random games."""
    rng = np.random.default_rng(seed)
    for _ in range(games):
        board, past = np.array([-1] * 8 + [0] * 16 + [1] * 8, np.int8), []
        for ply in range(100):
            n = tb.generate(board, OUTS, ACTS)
            if not n:
                break
            if ply % 5 == 3:
                yield board, Earlier(past)
            past.append(board)
            board = -OUTS[rng.integers(n)][::-1]


@pytest.fixture(scope='module')
def six():
    engine = rust.RustEngine(native=True)
    yield engine
    engine.close()


def look_up(engine, board):
    engine._ask(3, board)
    return int(np.frombuffer(engine._read(4), np.int32)[0])


@needs_built
@pytest.mark.parametrize('experts, width, plain', [(1, 512, False), (1, 512, True), (8, 1024, False), (8, 1024, True)])
def test_the_same_as_the_browser_engine(tmp_path, monkeypatch, experts, width, plain):
    monkeypatch.setenv('MAKHOS_WASM', BUILT)  # the published one may be older
    net = network(experts, tmp_path / 'net.npz', width)
    browser = rust.RustEngine(net, native=False)
    if plain:
        start = rust.subprocess.Popen
        monkeypatch.setattr(rust.subprocess, 'Popen', lambda command, **k: start(command + ['--plain'], **k))
    program = rust.RustEngine(net, native=True, six=False)
    assert program.native and not program.six and not browser.native
    cases = [c for c in positions()] + [(b, ()) for b in boards(400) if tb.is_legal_position(b)]
    assert len(cases) > 200
    for i, (board, past) in enumerate(cases):
        found = []
        for e in (browser, program):
            e.reset()
            said = [e.search(board, 2000, previous=past), e.search(board, 2000, previous=past, look=True)]
            if i % 5 == 0 and tb.generate(board, OUTS, ACTS):
                acts, scores, *_ = e.analyse(board, 3000, previous=past)
                said += [acts.tolist(), scores.tolist()]
            found.append(said)
        assert found[0] == found[1], board.tolist()
    browser.close()
    program.close()


def test_only_master_judges_the_moves_first():
    """`look` changes his searches, nobody else's, also when they take turns."""
    engine, other = (rust.RustEngine(native=True, six=False) for _ in range(2))
    looked = []

    class Watched:
        judges = True

        def __getattr__(self, name):
            return getattr(engine, name)

        def search(self, *args, look=False, **options):
            looked.append(look)
            return engine.search(*args, look=look, **options)

        def analyse(self, *args, look=False, **options):
            looked.append(look)
            return engine.analyse(*args, look=look, **options)

    changed = 0
    for board, past in list(positions(10))[::3]:
        state = MakhosState([[int(board[r * 4 + c // 2]) if (r + c) % 2 else 0 for c in range(8)] for r in range(8)])
        if len(state.get_legal_moves()) < 2:
            continue
        for style in STYLES:
            looked.clear()
            now = choose(state, style, Watched(), 6000, rng=random.Random(1))
            assert set(looked) == {style == 'master'}
            if style != 'master':  # `other` never meets him
                before = choose(state, style, other, 6000, rng=random.Random(1))
                assert (now.action, now.score, now.depth) == (before.action, before.score, before.depth)
        engine.reset()
        plain = engine.search(board, 20000, previous=past)
        engine.reset()
        changed += engine.search(board, 20000, previous=past, look=True) != plain
        assert engine.search(board, 20000, previous=past) == plain, 'something is left of the other kind of search'
    assert changed > 5
    engine.close()
    other.close()


@needs_built
def test_the_same_games_in_a_match(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKHOS_WASM', BUILT)  # the published one may be older
    other = network(1, tmp_path / 'net.npz')
    a, b = (fast.match(BEST_NET, other, [900, 700], 2, 16, seed=8, native=native) for native in (False, True))
    assert (a == b).all() and len(set(a)) > 1


def test_small_tables(six):
    rng, table, board = np.random.default_rng(2), np.load(tb.TABLE_PATH, mmap_mode='r'), np.zeros(32, np.int8)
    for i in rng.integers(0, len(table), 2000):
        tb.decode(int(i), board)
        assert look_up(six, board) == table[i]


def of_class(material, n, seed=0, wanted=lambda v: True):
    """(board, distance) of random positions with 6 pieces."""
    stored, rng = np.load(tb6.file_of(tb6.PATH, material), mmap_mode='r'), np.random.default_rng(seed)
    found = []
    while len(found) < n:
        i, board = int(rng.integers(len(stored))), np.zeros(32, np.int8)
        v = int(tb6.unpack(np.array([stored[i]]))[0])
        if tb6.unlocate(*material, i, board) and wanted(v):
            found.append((board, v))
    return found


@needs_six
def test_every_class_of_6_pieces(six):
    assert six.six
    for m in tb6.pairs(6):
        for material in {m, m[2:] + m[:2]}:
            for board, v in of_class(material, 25):
                assert look_up(six, board) == v


def play(engine, board, clock=0):
    """Both sides as the engine likes; the plies until the side to move at the end has lost, or None for a draw by the 50-ply rule."""
    past, ply = [], 0
    while True:
        n = tb.generate(board, OUTS, ACTS) if (board > 0).any() else 0
        if not n:
            return ply
        if clock >= 50:
            return None
        outs, act = OUTS[:n].copy(), engine.search(board, 2000, previous=Earlier(past))[0]
        after = outs[list(ACTS[:n]).index(act)]
        still = np.count_nonzero(after) == np.count_nonzero(board) and (after == 1).sum() == (board == 1).sum() and ((after == 1) == (board == 1)).all()
        clock = clock + 1 if still else 0
        past.append(board)
        board, ply = -after[::-1], ply + 1


@needs_six
def test_it_wins_as_fast_as_the_table_says(six):
    for material in [(1, 2, 0, 3), (2, 1, 2, 1), (3, 0, 3, 0), (0, 3, 0, 3)]:
        for board, v in of_class(material, 4, wanted=lambda v: 15 <= v < 50):
            action, score, depth, _ = six.search(board, 2000)
            assert score == WIN - v and depth
            if tb.generate(board, OUTS, ACTS) and np.count_nonzero(OUTS[0]) == 6:
                assert play(six, board) == v


@needs_six
def test_a_win_that_may_come_too_late_is_no_sure_win(six):
    board, v = of_class((0, 3, 1, 2), 1, wanted=lambda v: 31 <= v < 41)[0]
    long = of_class((2, 1, 2, 1), 1, wanted=lambda v: v > 60)[0][0]
    assert six.search(board, 2000)[1] == WIN - v
    # the kings have been moving for 30 plies; their places do not matter, the men do
    still = np.where(abs(board) == 1, board, 0)
    kings = [np.array(k) for k in (board[abs(board) == 2],)][0]
    free, rng, past = np.flatnonzero(still == 0), np.random.default_rng(0), []
    for i in range(30):
        b = still.copy()
        b[rng.choice(free, len(kings), replace=False)] = kings
        past.append(-b[::-1] if i % 2 else b)
    late = six.search(board, 2000, previous=Earlier(past))[1]
    assert 2800 < late < 3000
    assert six.search(board, 2000, previous=Earlier([-np.roll(b, 1) for b in past]))[1] == WIN - v  # other men: an earlier part of the game
    assert abs(six.search(long, 2000)[1]) < 20000 - 50


@needs_six
def test_files_that_are_missing_or_cut_short(tmp_path, monkeypatch):
    monkeypatch.setattr(tb6, 'PATH', str(tmp_path))
    assert rust.six_pieces() is None  # then it plays with 5 pieces
    engine = rust.RustEngine(native=True)
    assert engine.native and not engine.six and engine.search(boards(9)[8], 500)[3] > 0
    engine.close()
    for m in tb6.pairs(6):
        for material in {m, m[2:] + m[:2]}:
            np.save(tb6.file_of(str(tmp_path), material), np.zeros(10, np.int8))
    with pytest.raises(RuntimeError):
        rust.RustEngine(native=True)


def test_the_next_engine_takes_over(monkeypatch):
    monkeypatch.setattr(rust, 'native_engine', lambda: None)
    engine = rust.fast_engine()
    assert not getattr(engine, 'native', False)
    if isinstance(engine, rust.RustEngine):
        engine.close()


def test_trickster_plays_with_it(six):
    rng, played = random.Random(5), 0
    while played < 8:
        state = MakhosState()
        while not state.is_game_over()[0] and np.count_nonzero(to_vector(state.board, state.current_player)) > 7:
            state.make_move(rng.choice(state.get_legal_moves()))
        for _ in range(6):  # with 7, 6 and 5 pieces
            if state.is_game_over()[0]:
                break
            move = choose(state, 'trickster', six, nodes=5000).move
            assert move in state.get_legal_moves()
            state.make_move(move)
            played += 1


@needs_six
def test_training_games(tmp_path):
    games, n = fast.data(BEST_NET, 1000, 1, 0.05, out=str(tmp_path), seed=5, native=True, six=True)
    d = np.load(next(tmp_path.glob('*.npz')))
    assert games > 3 and len(d['boards']) == n > 100
    few = (np.abs(d['boards']) > 0).sum(1) == 6
    assert few.any() and (np.abs(d['scores'][few]) <= 15000).all() and set(d['results']) <= {-1, 0, 1}
