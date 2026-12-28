// Plays engine games with the browser's Rust engine, for makhos/learn/fast.py. One process per core.
//     node fast.mjs job.json      job: see fast.py. Prints one line of JSON at the end.
import { createReadStream, readFileSync, writeFileSync } from 'node:fs';
import { Readable } from 'node:stream';
import { load } from '../../engine/web/engine.js';
import { legal } from '../../engine/web/rules.js';
import { native } from '../engine/native.mjs';

const generate = board => legal(board).map(m => m.after);
const job = JSON.parse(readFileSync(process.argv[2]));
const wasm = readFileSync(process.env.MAKHOS_WASM ?? new URL('../../engine/web/engine-simd.wasm', import.meta.url));

async function browser(net, look) {
    const e = await load(wasm, readFileSync(net)), x = e.exports;
    await e.loadTable(Readable.toWeb(createReadStream(job.table)));
    e.wins = board => { new Int8Array(x.memory.buffer, x.board_ptr(), 32).set(board); return Math.sign(x.table_probe(1)); };
    e.close = () => {};
    if (look) x.look_first(1);
    return e;
}
const engines = [];
for (const [i, net] of job.nets.entries()) engines.push(job.native ? await native(job.native, net, job.table5, job.table6[i], 1, job.look[i]) : await browser(net, job.look[i]));
const starts = job.starts ? Int8Array.from(readFileSync(job.starts)) : null;

let seed = job.seed >>> 0; // mulberry32
const random = () => {
    seed = (seed + 0x6D2B79F5) >>> 0;
    let t = seed;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const below = n => Math.floor(random() * n);
const turned = b => Array.from({ length: 32 }, (_, i) => -b[31 - i] || 0);
const count = b => b.reduce((n, x) => n + (x !== 0), 0);

function opening(least, most) {
    for (;;) {
        let board = Array.from({ length: 32 }, (_, i) => i < 8 ? -1 : i > 23 ? 1 : 0), ok = true;
        for (let k = least + below(most - least + 1); k > 0 && ok; k--) {
            const outs = generate(board);
            if ((ok = outs.length > 0)) board = turned(outs[below(outs.length)]);
        }
        if (ok) return board;
    }
}

// The same rules as _game in nnue.py. Returns the result for the side that begins, or null if unfinished; `keep` gets the quiet positions
async function play(board, pair, nodes, blunder, keep) {
    for (const e of new Set(pair)) await e.reset();
    const past = [], keys = [];
    let clock = 0;
    for (let ply = 0; ply < 200; ply++) {
        const sign = ply % 2 ? -1 : 1, pieces = count(board);
        if (!board.some(x => x > 0)) return -sign;
        const engine = pair[ply % 2];
        if (pieces <= 5) return sign * await engine.wins(board) || 0;
        const key = board.join();
        let repeats = 0;
        for (let i = ply - 2; i >= 0; i -= 2) repeats += keys[i] === key;
        if (repeats >= 2 || clock >= 50) return 0;
        const outs = generate(board);
        if (!outs.length) return -sign;
        let next = outs[0];
        if (outs.length > 1) {
            const r = await engine.search(board, { previous: past, nodes: nodes[ply % 2] });
            if (r.depth > 0 && keep && count(outs[0]) === pieces) keep.push([board, r.score, ply, r.action, r.depth, r.nodes, pair[ply % 2] === engines[0] ? 0 : 1]);
            next = blunder && random() < blunder ? outs[below(outs.length)] : r.after;
            if (!r.depth && !next.some(Boolean)) next = outs[0];
        }
        clock++;
        for (let i = 0; i < 32; i++) if ((board[i] === 1 || board[i] < 0) && next[i] === 0) clock = 0;
        past.push(board); keys.push(key);
        board = turned(next);
    }
    return null;
}

// The searched positions of finished games, for `positions` in fast.py: the boards, and eight numbers for each
const bytes = [], numbers = [];
let games = 0;
function shelve(keep, result) {
    for (const [b, score, ply, ...more] of keep) {
        bytes.push(Int8Array.from(b));
        numbers.push(Math.max(-15000, Math.min(15000, score)), ply % 2 ? -result || 0 : result, games, ply, ...more);
    }
    games++;
}
function write() {
    const all = new Int8Array(bytes.length * 32);
    bytes.forEach((b, i) => all.set(b, i * 32));
    writeFileSync(job.out + '.boards', all);
    writeFileSync(job.out + '.numbers', Int32Array.from(numbers));
}

const begin = Date.now(), end = begin + job.seconds * 1000;
if (job.kind === 'data') {
    while (Date.now() < end) {
        const i = starts && below(starts.length / 32) * 32;
        const keep = [], board = starts ? Array.from(starts.subarray(i, i + 32)) : opening(2, 10);
        const result = await play(board, [engines[0], engines[0]], [job.nodes[0], job.nodes[0]], job.blunder, keep);
        if (result === null || !keep.length) continue;
        shelve(keep, result);
    }
    write();
    console.log(JSON.stringify({ games, positions: bytes.length }));
} else if (job.kind === 'speed') { // both search the same positions, in turn
    const spent = [0, 0], nodes = [0, 0];
    for (let r = 0; r < 60; r++) {
        const board = opening(4, 24);
        for (const k of r % 2 ? [0, 1] : [1, 0]) {
            await engines[k].reset();
            const at = performance.now();
            nodes[k] += (await engines[k].search(board, { nodes: job.nodes[k] })).nodes;
            spent[k] += performance.now() - at;
        }
    }
    console.log(JSON.stringify({ speeds: nodes.map((n, k) => 1000 * n / spent[k]) }));
} else { // match: network 0 against network 1, every start twice with sides exchanged
    const scores = [];
    while (scores.length < 2 * job.pairs) {
        const i = starts && below(starts.length / 32) * 32;
        const board = starts ? Array.from(starts.subarray(i, i + 32)) : opening(4, 8);
        for (const swap of [false, true]) {
            const keep = job.save ? [] : null;
            const r = await play(board, swap ? [engines[1], engines[0]] : engines, swap ? [job.nodes[1], job.nodes[0]] : job.nodes, 0, keep) ?? 0;
            if (keep?.length) shelve(keep, r);
            scores.push(((swap ? -r : r) + 1) / 2);
        }
    }
    if (job.save) write();
    console.log(JSON.stringify({ scores }));
}
for (const e of engines) e.close();
