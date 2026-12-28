"""
The Rust engine in the place of AlphaBeta: the same search with integers, several times as fast.

    engine = fast_engine()      the first of these that works here:
        RustEngine              as a program (engine/src/native.rs). It also knows every 6-piece position if data/table6 is there
        RustEngine(native=False)    the engine of the web app in node, with the small endgame table
        AlphaBeta               Python

The program has to be built once and after every change of its source: see BUILD.

Everything that only needs `search`, `analyse` and `reset` gets faster without a change; the table, the weights and the network
are still there for the tricks. It runs as a process of its own that ends with this one; should it stop earlier, the Python
search takes over in the middle of the game.
"""
import atexit
import os
import shutil
import subprocess
import tempfile

import numpy as np

from makhos.engine import tablebase as tb, tablebase6 as tb6
from makhos.engine.alphabeta import BEST_NET, AlphaBeta, load_net
from makhos.paths import DATA, ROOT

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rust.mjs')
SMALL_TABLE = os.path.join(DATA, 'small_table_5_step2.bin')
MOST = 512  # earlier positions
CACHE = 20  # the program remembers 2 ** CACHE positions, 16 bytes each, like the web app
SOURCE = os.path.join(ROOT, 'engine')
PROGRAM = os.path.join(SOURCE, 'target', 'native', 'release', 'makhos.exe' if os.name == 'nt' else 'makhos')
TRAINING = os.path.join(SOURCE, 'target', 'training', 'release', os.path.basename(PROGRAM))  # only for the processor it was built on: makhos/learn/build.py
COMPACT = os.environ.get('MAKHOS_COMPACT') or os.path.join(DATA, 'compact_6.bin')  # who wins with 6 pieces: engine/src/compact.rs
KEPT = np.dtype([('board', np.int8, 32), ('score', np.int32), ('depth', np.int32), ('nodes', np.int32), ('ply', np.int32), ('kind', np.int32)])
BUILD = 'in engine: cargo build --release --features native --bin makhos --target-dir target/native'


def _newest(program, build):
    if not os.path.exists(program):
        return None
    source = [os.path.join(SOURCE, 'Cargo.toml')] + [f.path for f in os.scandir(os.path.join(SOURCE, 'src'))]
    if max(map(os.path.getmtime, source)) > os.path.getmtime(program):
        print(program, 'is older than its source,', build, flush=True)
        return None
    return program


def native_engine():
    """The program, or None if it has not been built since its source changed."""
    return _newest(PROGRAM, BUILD)


def training_engine():
    """The program built for the processor of this PC, for training games and matches; without it the usual one."""
    return _newest(TRAINING, 'python -m makhos.learn.build --training') or native_engine()


def six_pieces():
    """The folder with the 6-piece files if all of them are there."""
    files = {tb6.file_of(tb6.PATH, m) for x in tb6.pairs(6) for m in (x, x[2:] + x[:2])}
    return tb6.PATH if all(map(os.path.exists, files)) else None


LOOK = 16  # added to the kind of a request, see engine/src/native.rs


class RustEngine(AlphaBeta):
    judges = True  # it knows `look`

    def __init__(self, net=BEST_NET, table=None, native=None, six=True, memory=256, cache=CACHE, threads=1, harvest=None, bounds=False):
        """net: file of a network 512 or 1,024 wide. native: the program or node, default the program if it is there.
        six: use the 6-piece files if they are there; or the name of a compact file (engine/src/compact.rs). Only the program can.
        memory: MB for `prove`, taken when it is first asked.
        cache: more than CACHE pays for searches of a second or longer; only the program can.
        threads: processes that search together (engine/src/cores.rs), only the program. With more than 1 a search cannot be repeated exactly.
        harvest: allow `harvest`, with scores at least so deep; bounds: also positions of which it only knows a limit."""
        from makhos.learn.fast import integers
        program = None if native is False else native_engine()
        if native and not program:
            raise ValueError('the native engine is not built')
        if harvest and not program:
            raise ValueError('only the native engine can harvest')
        self.process = None
        super().__init__(table=table, net=load_net(net))
        self.file, self.depth, self.draw = net, 0, 0
        folder = tempfile.mkdtemp()
        try:
            with open(os.path.join(folder, 'net.bin'), 'wb') as f:
                f.write(integers(net))
            folder6 = (six if isinstance(six, str) else six_pieces() if six else None) if program else None
            options = [f'--memory={memory}', f'--cache={cache}'] + ([f'--harvest={harvest}'] + ['--bounds'] * bounds if harvest else [])
            command = [program, f.name, tb.TABLE_PATH] + [folder6] * bool(folder6) + options if program else ['node', SCRIPT, f.name, SMALL_TABLE]
            if threads > 1:
                if not program:
                    raise ValueError('only the native engine uses several cores')
                command.append(f'--threads={threads}')
            self.native, self.six = bool(program), bool(folder6)
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self._read(4)  # it has read both files
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        atexit.register(self.close)

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.kill()
            self.process.wait()

    def _read(self, n):
        said = self.process.stdout.read(n)
        if len(said) != n:
            raise RuntimeError('the Rust engine has stopped')
        return said

    def _ask(self, kind, board, depth=0, nodes=0, previous=(), seconds=None, draw=0):
        if draw != self.draw and self.native:
            self.draw = draw
            self._ask(10, board, draw, draw=draw)
            self._read(4)
        boards = np.asarray(getattr(previous, 'boards', ()), np.int8).reshape(-1, 32)[-MOST:]
        if len(previous) and not len(boards):
            raise ValueError('the Rust engine needs the earlier boards: use previous_hashes()')
        ms = 0 if seconds is None else max(1, int(seconds * 1000))
        self.process.stdin.write(np.array([kind, depth, min(nodes, 2 ** 31 - 1), len(boards), ms], np.int32).tobytes()
                                 + np.asarray(board, np.int8).tobytes() + boards.tobytes())
        self.process.stdin.flush()

    def _lost(self, error):
        print('the Rust engine has stopped, going on with the slower one:', error, flush=True)
        self.close()
        self.process = None
        super().reset()

    def reset(self):
        if self.process:
            try:
                self._ask(2, np.zeros(32, np.int8))
                self._read(4)
                return
            except (OSError, RuntimeError) as e:
                self._lost(e)
        super().reset()

    def search(self, board, max_nodes=50000, max_depth=60, previous=(), seconds=None, look=False, draw=0):
        """As AlphaBeta.search. In node a draw is always worth 0.
        look: judge the moves first and then choose how deep. Only for Master (makhos/play/styles.py asks for it): the others play as always."""
        if not self.process:
            return super().search(board, max_nodes, max_depth, previous, seconds, draw)
        try:
            self._ask(LOOK * look, board, max_depth, max_nodes, previous, seconds, draw)
            action, score, self.depth, nodes = np.frombuffer(self._read(16), np.int32).tolist()
        except (OSError, RuntimeError) as e:
            self._lost(e)
            return super().search(board, max_nodes, max_depth, previous, seconds, draw)
        return action, score, self.depth, nodes

    def harvest(self, board, max_nodes=50000, previous=()):
        """`search`, and the quiet positions inside its tree of which it learned the score (engine/src/harvest.rs).
        Returns (action, score, depth, nodes), rows of KEPT. A won or lost score counts the moves from `board`."""
        self._ask(8, board, 60, max_nodes, previous)
        said = np.frombuffer(self._read(16), np.int32).tolist()
        self._read(32)
        n = int(np.frombuffer(self._read(4), np.int32)[0])
        return said, np.frombuffer(self._read(n * KEPT.itemsize), KEPT)

    def many(self, boards, max_nodes=50000):
        """Searches up to 512 boards one by one, each with an empty table, without a word to Python in between. Returns
        (n, 4) action, score, depth, nodes; how many rows of the harvest each has; all those rows of KEPT."""
        boards = np.asarray(boards, np.int8).reshape(-1, 32)
        if not 1 <= len(boards) <= 512:
            raise ValueError('1 to 512 boards')
        self.process.stdin.write(np.array([9, 0, max_nodes, len(boards) - 1, 0], np.int32).tobytes() + boards.tobytes())
        self.process.stdin.flush()
        said = np.frombuffer(self._read(16 * len(boards)), np.int32).reshape(-1, 4)
        counts = np.frombuffer(self._read(4 * len(boards)), np.int32)
        return said, counts, np.frombuffer(self._read(int(counts.sum()) * KEPT.itemsize), KEPT)

    def analyse(self, board, max_nodes=200000, max_depth=60, previous=(), seconds=None, look=False, draw=0):
        """As AlphaBeta.analyse; the depth is that of the last search, because the engine does not tell. It is never 0."""
        if not self.process:
            return super().analyse(board, max_nodes, max_depth, previous, seconds, draw)
        if max_depth < 60:
            raise ValueError('the Rust engine always analyses as deep as the positions allow')
        try:
            self._ask(1 + LOOK * look, board, 0, max_nodes, previous, seconds, draw)
            n = int(np.frombuffer(self._read(4), np.int32)[0])
            scores, boards = np.frombuffer(self._read(4 * n), np.int32), np.frombuffer(self._read(32 * n), np.int8).reshape(-1, 32)
        except (OSError, RuntimeError) as e:
            self._lost(e)
            return super().analyse(board, max_nodes, max_depth, previous, seconds, draw)
        outs, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
        count = tb.generate(np.ascontiguousarray(board, np.int8), outs, acts)
        known = {b.tobytes(): s for b, s in zip(boards, scores.tolist())}
        return acts[:count].copy(), np.array([known[o.tobytes()] for o in outs[:count]], np.int64), max(1, self.depth), max_nodes


    def prove(self, board, wins, thousands):
        """
        Does the side to move win (wins=True) or lose (False)? (1 yes, -1 no, 0 not found out, thousands of positions used).
        Yes and no are proofs, down to the endgame tables; the 50-ply rule is left out. See engine/src/prove.rs.
        """
        if not (self.process and self.native):
            raise ValueError('only the native engine proves')
        self._ask(5, board, 1 if wins else -1, thousands)
        return tuple(np.frombuffer(self._read(8), np.int32).tolist())

    def proving_move(self, board, wins):
        """After `prove`: the board, seen by the other side, after the move that wins (wins=True) or holds. None if it is not kept."""
        self._ask(7, board, 1 if wins else -1)
        after = np.frombuffer(self._read(32), np.int8).copy()
        return after if after.any() else None

    def forget_proofs(self):
        self._ask(6, np.zeros(32, np.int8))
        self._read(8)


def fast_engine(net=BEST_NET, table=None, cache=CACHE):
    node = shutil.which('node') and os.path.exists(SMALL_TABLE)
    for native in [True] * bool(native_engine()) + [False] * bool(node):
        try:
            return RustEngine(net, table, native, cache=cache)
        except (OSError, RuntimeError, ValueError) as e:
            print('the Rust engine does not start, using a slower one:', e, flush=True)
    return AlphaBeta(table=table, net=load_net(net))
