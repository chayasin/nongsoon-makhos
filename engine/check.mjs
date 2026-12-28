// Called by check.py: the same positions in every version of the browser engine
import { readFileSync } from 'node:fs';
import { load } from './web/engine.js';
import { JsEngine } from './web/js-engine.js';

const at = f => readFileSync(new URL(`./web/${f}`, import.meta.url));
const { nodes, cases } = JSON.parse(readFileSync(process.argv[2]));
const net = at('net.bin');
let bad = 0;
for (const [name, engine] of [
    ['WebAssembly', await load(at('engine.wasm'), net)],
    ['WebAssembly with SIMD', await load(at('engine-simd.wasm'), net)],
    ['JavaScript', new JsEngine(net)]]) {
    let wrong = 0;
    for (const c of cases) {
        engine.reset();
        const r = engine.search(c.board, { previous: c.past, nodes });
        const same = String([r.action, r.score, r.depth, r.nodes]) === String(c.result) && engine.evaluate(c.board) === c.integer;
        if (!same && !wrong++) console.log('first difference:', c.board.join(), c.result, r, c.integer, engine.evaluate(c.board));
    }
    console.log(`${name}: ${cases.length - wrong} of ${cases.length} the same as Python (move, score, depth, positions, evaluation)`);
    bad += wrong;
}
process.exit(bad ? 1 : 0);
