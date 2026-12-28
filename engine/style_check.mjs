// Called by style_check.py: the same choices in the browser engine
import { readFileSync } from 'node:fs';
import { load } from './web/engine.js';

const at = f => readFileSync(new URL(f, import.meta.url));
const { nodes, cases } = JSON.parse(readFileSync(process.argv[2]));
const engine = await load(at('./web/engine-simd.wasm'), at('./web/net.bin'));
await engine.loadTable(new Blob([at('../data/small_table_5_step2.bin')]).stream());
let wrong = 0, time = 0, slowest = 0;
for (const c of cases) {
    const start = performance.now();
    const r = engine.choose(c.board, { previous: c.past, quiet: c.quiet, nodes });
    const took = performance.now() - start;
    time += took; slowest = Math.max(slowest, took);
    const same = String(r.after) === String(c.after) && r.reason === c.reason && r.score === c.score && r.depth === c.depth && r.drop === c.drop;
    if (!same && wrong++ < 3) console.log('different:', c.board.join(), { python: { ...c, board: 0, past: c.past.length }, here: r });
}
console.log(`${cases.length - wrong} of ${cases.length} decisions the same as Python; ${(time / cases.length).toFixed(0)} ms each, slowest ${slowest.toFixed(0)}`);
process.exit(wrong ? 1 : 0);
