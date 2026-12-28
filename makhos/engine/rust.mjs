// The Rust engine as a process for makhos/engine/rust.py. Requests on stdin, answers on stdout, little endian:
//   request   kind (0 search, 1 analyse, 2 reset), depth, nodes, number of earlier boards, milliseconds (0: no limit): int32 x 5; the board; the earlier boards
//             kind + 16, for 0 and 1: judge the moves first (engine/src/native.rs)
//   answer    search: action, score, depth, nodes: int32 x 4.  analyse: n, then n scores, then n boards.  reset: 0
import { createReadStream, readFileSync } from 'node:fs';
import { Readable } from 'node:stream';
import { load } from '../../engine/web/engine.js';

const [net, table] = process.argv.slice(2);
// MAKHOS_WASM: another build than the published one, for tests
const engine = await load(readFileSync(process.env.MAKHOS_WASM ?? new URL('../../engine/web/engine-simd.wasm', import.meta.url)), readFileSync(net));
await engine.loadTable(Readable.toWeb(createReadStream(table)));
const e = engine.exports, FOREVER = 1e12;

function answer(asked, depth, nodes, past, ms, boards) {
    const kind = asked & 15;
    e.look_first(asked & 16);
    if (kind === 2) { e.reset(); return Int32Array.of(0); }
    const memory = e.memory.buffer;
    new Int8Array(memory, e.board_ptr(), 32).set(boards.subarray(0, 32));
    new Int8Array(memory, e.previous_ptr(), past * 32).set(boards.subarray(32));
    if (kind === 0) {
        e.search(past, depth, nodes, ms || FOREVER);
        return new Int32Array(e.memory.buffer, e.result_ptr(), 4).slice();
    }
    const n = e.analyse(past, nodes, ms || FOREVER), all = new Uint8Array(4 + n * 36);
    new Int32Array(all.buffer, 0, 1)[0] = n;
    all.set(new Uint8Array(e.memory.buffer, e.scores_ptr(), n * 4), 4);
    all.set(new Uint8Array(e.memory.buffer, e.outs_ptr(), n * 32), 4 + n * 4);
    return all;
}

process.stdout.write(Buffer.from(Int32Array.of(1).buffer)); // ready
let rest = Buffer.alloc(0);
for await (const part of process.stdin) {
    rest = Buffer.concat([rest, part]);
    while (rest.length >= 20) {
        const [kind, depth, nodes, past, ms] = [0, 4, 8, 12, 16].map(i => rest.readInt32LE(i)), end = 20 + 32 * (past + 1);
        if (rest.length < end) break;
        const said = answer(kind, depth, nodes, past, ms, new Int8Array(rest.buffer, rest.byteOffset + 20, 32 * (past + 1)));
        process.stdout.write(Buffer.from(said.buffer, said.byteOffset, said.byteLength));
        rest = rest.subarray(end);
    }
}
