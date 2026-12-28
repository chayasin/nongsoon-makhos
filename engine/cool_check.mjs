// Called by cool_check.py: the same calls in one build of the browser engine; prints the answers and the times
import { readFileSync } from 'node:fs';

const [cases, build] = process.argv.slice(2);
const { tricks, expected, sorts, exps } = JSON.parse(readFileSync(cases));
const { instance } = await WebAssembly.instantiate(readFileSync(build), { env: { now: () => performance.now() } });
const e = instance.exports;
const net = readFileSync(new URL('./web/net.bin', import.meta.url));
new Uint8Array(e.memory.buffer, e.net_ptr(), net.length).set(net);
if (!e.set_net(net.length)) throw new Error('The network does not fit this engine');

// the memory may grow (and its buffer move) at the first call, so the views are made anew each time
const write = numbers => new Int8Array(e.memory.buffer, e.cool_in_ptr(), numbers.length).set(numbers);
const read = n => Array.from(new Float64Array(e.memory.buffer, e.cool_out_ptr(), n));
const timed = f => {
    const start = performance.now();
    const n = f();
    return [n, performance.now() - start];
};

const answers = { tricks: [], tricks_ms: [], expected: [], expected_ms: [], sorts: [], exps: exps.map(x => e.cool_exp(x)) };
// let the compiler of node get to its fast code before timing
for (const c of tricks.slice(0, 200)) { write(c.board); e.cool_tricks(); }
for (const c of expected.slice(0, 20)) { write(c.outs.flat()); e.cool_expected(c.outs.length, c.turns); }

for (const c of tricks) {
    write(c.board);
    const [n, ms] = timed(() => e.cool_tricks());
    answers.tricks.push(read(n));
    answers.tricks_ms.push(ms);
}
for (const c of expected) {
    write(c.outs.flat());
    const [, ms] = timed(() => e.cool_expected(c.outs.length, c.turns));
    answers.expected.push(read(c.outs.length));
    answers.expected_ms.push(ms);
}
for (const c of sorts) {
    write(c.scores);
    e.cool_argsort(c.scores.length);
    answers.sorts.push(read(c.scores.length));
}
process.stdout.write(JSON.stringify(answers));
