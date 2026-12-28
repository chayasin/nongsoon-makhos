// Called by finders_check.py: run the finders of the WebAssembly engine on a list of boards.
//     node finders_check.mjs engine.wasm job.json answer.json
import { createReadStream, readFileSync, writeFileSync } from 'node:fs';
import { Readable } from 'node:stream';
import { loadTable } from './web/engine.js';

const [wasm, jobFile, out] = process.argv.slice(2);
const { mode, table, boards, jobs } = JSON.parse(readFileSync(jobFile));
const { instance } = await WebAssembly.instantiate(readFileSync(wasm), { env: { now: () => performance.now() } });
const e = instance.exports;
if (!e.finders_run) throw new Error('This engine has no finders_run');
// the real table; an engine built with the made-up one needs nothing
if (table) await loadTable(e, Readable.toWeb(createReadStream(new URL('./web/table.bin', import.meta.url))));

const put = b => new Int8Array(e.memory.buffer, e.board_ptr(), 32).set(b);
const run = j => e.finders_run(j.which, j.offers, j.limit, j.least);
const rows = () => {
    const at = e.finders_report_ptr(), n = new Int32Array(e.memory.buffer, at, 1)[0];
    return Array.from(new Int32Array(e.memory.buffer, at + 4, n * 10));
};

const answer = jobs.map(j => {
    if (mode === 'time') { // microseconds per board
        let calls = 0;
        const start = performance.now();
        do {
            for (const b of boards) { put(b); run(j); calls++; }
        } while (performance.now() - start < 500);
        return (performance.now() - start) * 1000 / calls;
    }
    return boards.map(b => {
        put(b);
        run(j);
        const r = rows();
        if (mode === 'compare') return r;
        // screen: which kinds of entry this board has, as bits (the kind for analyse, else bit 0)
        let mask = 0;
        for (let i = 0; i < r.length; i += 10) if (r[i]) mask |= 1 << (j.which === 1 ? r[i + 1] : 0);
        return mask;
    });
});
writeFileSync(out, JSON.stringify(answer));
