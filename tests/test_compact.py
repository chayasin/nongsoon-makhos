"""The compact table of 6 pieces (engine/src/compact.rs), as a program and in WebAssembly."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from makhos.engine import rust, tablebase as tb, tablebase6 as tb6
from makhos.engine.alphabeta import BEST_NET, WIN
from makhos.learn.fast import integers
from makhos.paths import ROOT
from tests.test_native import ACTS, OUTS, Earlier, look_up, needs_six, of_class, positions

pytestmark = pytest.mark.skipif(not (rust.native_engine() and os.path.exists(rust.COMPACT)), reason='needs the native engine and ' + rust.COMPACT)
WASM = [os.path.join(ROOT, 'engine', 'target', kind, 'wasm32-unknown-unknown', 'release', 'makhos_engine.wasm') for kind in ('simd', 'plain')]
needs_wasm = pytest.mark.skipif(not (shutil.which('node') and all(map(os.path.exists, WASM))), reason='needs node and the engine built by engine/build.sh')
SCRIPT = """
import { createReadStream, readFileSync } from 'node:fs';
import { Readable } from 'node:stream';
const [root, net, table5, compact, asked, ...wasm] = process.argv.slice(1), from = f => import('file:///' + (root + f).replaceAll('\\\\', '/'));
const { load } = await from('/engine/web/engine.js');
const { few, more } = JSON.parse(readFileSync(asked)), file = new Uint8Array(readFileSync(compact)), said = [], whole = bytes => new Blob([bytes]).stream();
for (const w of wasm) {
    const e = await load(readFileSync(w), readFileSync(net)), x = e.exports;
    const search = () => more.map(b => { e.reset(); const r = e.search(b, { nodes: 4000 }); return [r.action, r.score, r.depth, r.nodes]; });
    const tricks = () => more.map(b => { e.reset(); return e.choose(b, { style: 'trickster', nodes: 4000 }); });
    const game = () => { e.reset(); return JSON.stringify(more.map(b => e.choose(b, { style: 'trickster', nodes: 4000, keep: true }))); };
    const look = () => few.map(b => { new Int8Array(x.memory.buffer, x.board_ptr(), 32).set(b); return x.compact_probe(); });
    await e.loadTable(Readable.toWeb(createReadStream(table5)));
    const without = search(), tricky = tricks(), played = game();
    let refused = 0;
    for (const at of [0, 9, 25, 40, 5000, file.length >> 1, file.length - 1, -1]) {
        const bad = at < 0 ? file.slice(0, -1) : file.slice();
        if (at >= 0) bad[at] ^= 4;
        try { await e.loadSix(whole(bad)); } catch { refused++; }
    }
    const still = JSON.stringify(search()) === JSON.stringify(without) && look().every(r => r === 127);
    await e.loadSix(whole(file));
    said.push({ refused, still, look: look(), search: search(), trickster: JSON.stringify(tricks()) === JSON.stringify(tricky) && game() === played });
}
console.log(JSON.stringify(said));
"""


@pytest.fixture(scope='module')
def compact():
    engine = rust.RustEngine(native=True, six=rust.COMPACT)
    yield engine
    engine.close()


def every_class(n):
    return [(b, v) for m in tb6.pairs(6) for x in sorted({m, m[2:] + m[:2]}) for b, v in of_class(x, n)]


@needs_six
def test_every_class(compact):
    for board, v in every_class(40):
        assert look_up(compact, board) == np.sign(v), board.tolist()


@needs_six
@needs_wasm
def test_in_webassembly(compact, tmp_path):
    few = every_class(3)
    more = [b for b, _ in positions(20) if 6 <= np.count_nonzero(b) <= 9][:40] + [b for b, _ in few[::12]]
    (tmp_path / 'net').write_bytes(integers(BEST_NET))
    (tmp_path / 'asked').write_text(json.dumps(dict(few=[b.tolist() for b, _ in few], more=[b.tolist() for b in more])))
    said = json.loads(subprocess.run(['node', '--input-type=module', '-e', SCRIPT, ROOT, tmp_path / 'net', rust.SMALL_TABLE, rust.COMPACT, tmp_path / 'asked', *WASM],
                                     capture_output=True, text=True, check=True).stdout)
    program = []
    for b in more:
        compact.reset()
        program.append(list(compact.search(b, 4000)))
    for s in said:
        assert s['refused'] == 8 and s['still'], 'a damaged file has to change nothing'
        assert s['look'] == [np.sign(v) for _, v in few]
        assert s['search'] == program
        assert s['trickster'], 'Trickster plays as without the file'


def test_a_damaged_file_stops_the_program(tmp_path):
    with open(rust.COMPACT, 'rb') as f:
        file = bytearray(f.read())
    file[len(file) // 3] ^= 1
    (tmp_path / 'bad.bin').write_bytes(file)
    with pytest.raises(RuntimeError):
        rust.RustEngine(native=True, six=str(tmp_path / 'bad.bin'))


@needs_six
def test_wins_come_home_without_distances(compact):
    """Against the longest defence, that of the full table."""
    full = rust.RustEngine(native=True)
    for board, v in [x for m in [(2, 1, 2, 1), (3, 0, 3, 0), (3, 1, 2, 0), (1, 2, 1, 2)] for x in of_class(m, 5, wanted=lambda v: 9 <= v < 26)]:
        past, clock, ply = [], 0, 0
        compact.reset()
        while (board > 0).any() and (n := tb.generate(board, OUTS, ACTS)):
            assert clock < 50
            outs, acts = OUTS[:n].copy(), list(ACTS[:n])
            action, score = (full if ply % 2 else compact).search(board, 20000, previous=Earlier(past))[:2]
            assert ply or 9000 < score <= WIN
            after = outs[acts.index(action)]
            still = np.count_nonzero(after) == np.count_nonzero(board) and ((after == 1) == (board == 1)).all()
            past.append(board)
            board, clock, ply = -after[::-1], clock + 1 if still else 0, ply + 1
        assert ply % 2, 'the side that was winning has lost'
    full.close()
