// The endgame table in WebAssembly against the full Python table. Run through table_check.py.
//     node table_check.mjs few|sample|all|damaged|speed engine.wasm small_table_5_step2.bin tablebase_5.npy [...]
import { closeSync, createReadStream, openSync, readFileSync, readSync } from 'node:fs';
import { Readable } from 'node:stream';
import { pathToFileURL } from 'node:url';
import { deflateSync, inflateSync } from 'node:zlib';
import { loadTable } from './web/engine.js';

// ---------------------------------------------------------------- positions of the full table

const INVALID = 127;
const BINOM = Array.from({ length: 33 }, () => new Array(6).fill(0));
for (let n = 0; n <= 32; n++) {
    BINOM[n][0] = 1;
    for (let k = 1; k <= 5 && n; k++) BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}
const OFFSETS = [0, 0, 0];
for (let n = 2; n <= 5; n++) OFFSETS[n + 1] = OFFSETS[n] + BINOM[32][n] * 4 ** n;
const PIECE = [1, 2, -1, -2];

function squaresOf(rank, n) {
    const squares = new Array(n);
    for (let k = n, s = 31; k > 0; k--, s--) {
        while (BINOM[s][k] > rank) s--;
        rank -= BINOM[s][k];
        squares[k - 1] = s;
    }
    return squares;
}

function decode(index, board) {
    let n = 2;
    while (index >= OFFSETS[n + 1]) n++;
    index -= OFFSETS[n];
    const squares = squaresOf(Math.floor(index / 4 ** n), n);
    board.fill(0);
    for (let k = n - 1, code = index % 4 ** n; k >= 0; k--, code >>= 2) board[squares[k]] = PIECE[code & 3];
}

function fullTable(path) {
    const file = openSync(path, 'r'), head = Buffer.alloc(10);
    readSync(file, head, 0, 10, 0);
    const start = 10 + head.readUInt16LE(8), table = new Int8Array(OFFSETS[6]);
    for (let at = 0; at < table.length;) at += readSync(file, table, at, table.length - at, start + at);
    closeSync(file);
    return table;
}

// ---------------------------------------------------------------- the engine

const instantiate = async path => (await WebAssembly.instantiate(readFileSync(path), { env: { now: () => performance.now() } })).instance.exports;
const fromFile = path => Readable.toWeb(createReadStream(path));
// views are made again on every call, because memory may have grown
const boardOf = e => new Int8Array(e.memory.buffer, e.board_ptr(), 32);

function random(seed) { // xorshift: the same positions in every run
    let x = seed >>> 0 || 1;
    return limit => {
        x ^= x << 13; x >>>= 0;
        x ^= x >>> 17;
        x ^= x << 5; x >>>= 0;
        return Math.floor(x / 2 ** 32 * limit);
    };
}

function compare(e, table) {
    const board = boardOf(e), turned = new Int8Array(32);
    const count = { legal: 0, impossible: 0, wrong: 0 };
    const report = (index, what, got) => {
        if (!count.wrong++) console.log(`first difference: entry ${index}, table ${table[index]}, ${what} ${got}`);
    };
    return {
        count,
        // value of the position now on the board
        value(index) {
            const v = table[index], got = e.table_probe(0);
            v === INVALID ? count.impossible++ : count.legal++;
            if (got !== v) report(index, 'value', got);
        },
        // value, result and child_value of one entry
        all(index) {
            decode(index, board);
            this.value(index);
            const v = table[index], got = e.table_probe(1);
            if (got !== (v === INVALID ? INVALID : Math.sign(v))) report(index, 'result', got);
            if (v === INVALID) return;
            turned.set(board);
            for (let i = 0; i < 32; i++) board[i] = -turned[31 - i];
            const child = e.table_probe(2);
            if (child !== v) report(index, 'child_value', child);
        },
    };
}

// every entry from lo to hi, without decoding each one by itself
function sweep(e, table, n, fromRank, toRank, check) {
    const board = boardOf(e);
    for (let rank = fromRank; rank < toRank; rank++) {
        const squares = squaresOf(rank, n), base = OFFSETS[n] + rank * 4 ** n;
        board.fill(0);
        for (let code = 0; code < 4 ** n; code++) {
            for (let k = 0; k < n; k++) board[squares[k]] = PIECE[code >> 2 * (n - 1 - k) & 3];
            check.value(base + code);
        }
    }
}

async function loaded(wasm, bin) {
    const e = await instantiate(wasm);
    await loadTable(e, fromFile(bin));
    return e;
}

const finish = (name, { legal, impossible, wrong }) => {
    console.log(`${name}: ${legal.toLocaleString('en')} legal and ${impossible.toLocaleString('en')} impossible entries, ${wrong} differences`);
    return wrong;
};

const modes = {
    // every 2, 3 and 4 piece entry, then result and child_value on a part of them
    async few(wasm, bin, npy) {
        const e = await loaded(wasm, bin), table = fullTable(npy), check = compare(e, table);
        for (let n = 2; n <= 4; n++) sweep(e, table, n, 0, BINOM[32][n], check);
        const wrong = finish('2 to 4 pieces, every entry', check.count);
        const more = compare(e, table), pick = random(7);
        for (let i = 0; i < 300000; i++) more.all(pick(OFFSETS[5]));
        // the opponent has nothing left
        const board = boardOf(e);
        board.fill(0);
        board[12] = 1;
        if (e.table_probe(2) !== -1) more.count.wrong++;
        return wrong + finish('2 to 4 pieces, result and child_value', more.count);
    },

    async sample(wasm, bin, npy, size) {
        const e = await loaded(wasm, bin), table = fullTable(npy), check = compare(e, table), pick = random(12345);
        while (check.count.legal < Number(size)) check.all(OFFSETS[5] + pick(OFFSETS[6] - OFFSETS[5]));
        let wrong = finish('5 pieces, random (value, result, child_value)', check.count);
        const long = compare(e, table);
        let longest = 0;
        for (let i = OFFSETS[5]; i < OFFSETS[6]; i++) {
            if (table[i] >= 80 && table[i] !== INVALID) {
                long.all(i);
                longest = Math.max(longest, table[i]);
            }
        }
        return wrong + finish(`5 pieces, every win of 80 plies or more (longest ${longest})`, long.count);
    },

    // every 5-piece entry, one of several parts
    async all(wasm, bin, npy, part, parts) {
        const e = await loaded(wasm, bin), table = fullTable(npy), check = compare(e, table);
        // blocks of ranks are dealt out in turn, so that the parts take about equally long
        for (let lo = Number(part) * 64; lo < BINOM[32][5]; lo += Number(parts) * 64) {
            sweep(e, table, 5, lo, Math.min(lo + 64, BINOM[32][5]), check);
        }
        console.log(`COUNT ${check.count.legal} ${check.count.impossible} ${check.count.wrong}`);
        return check.count.wrong;
    },

    async damaged(wasm, bin) {
        const e = await instantiate(wasm), good = readFileSync(bin);
        const [a, b, c, lost] = [12, 16, 20, 24].map(at => good.readUInt32LE(at));
        const starts = [28, 28 + a, 28 + a + b];
        const parts = [good.subarray(28, 28 + a), good.subarray(28 + a, 28 + a + b), good.subarray(28 + a + b)];
        const edit = change => { const x = Buffer.from(good); change(x); return x; };
        const word = (at, value) => edit(x => x.writeUInt32LE(value >>> 0, at));
        // a sound file around other contents: stream `which` replaced, with a matching length in the header
        const rebuilt = (which, change, lostSays) => {
            const packed = parts.slice();
            packed[which] = deflateSync(change(Buffer.from(inflateSync(parts[which]))), { level: 1 });
            const head = Buffer.from(good.subarray(0, 28));
            packed.forEach((p, i) => head.writeUInt32LE(p.length, 12 + 4 * i));
            if (lostSays !== undefined) head.writeUInt32LE(lostSays, 24);
            return Buffer.concat([head, ...packed]);
        };
        const cases = {
            'empty': Buffer.alloc(0),
            'cut in the magic': good.subarray(0, 5),
            'cut in the header': good.subarray(0, 27),
            'header only': good.subarray(0, 28),
            'cut in stream 1': good.subarray(0, starts[0] + (a >> 1)),
            'cut in stream 2': good.subarray(0, starts[1] + (b >> 1)),
            'cut in stream 3': good.subarray(0, starts[2] + (c >> 1)),
            'last byte missing': good.subarray(0, good.length - 1),
            'one byte too many': Buffer.concat([good, Buffer.from([0])]),
            'wrong magic': edit(x => x.write('MAKHOS5X')),
            'step 0': word(8, 0),
            'step 4': word(8, 4),
            'length 1 too small': word(12, a - 1),
            'length 1 too large': word(12, a + 1),
            'lengths 1 and 2 swapped': edit(x => { x.writeUInt32LE(b, 12); x.writeUInt32LE(a, 16); }),
            'length 2 flipped': word(16, ~b),
            'length 3 huge': word(20, 0xffffffff),
            'distances: size zero': word(24, 0),
            'distances: one fewer': word(24, lost - 1),
            'distances: one more': word(24, lost + 1),
            'distances: huge size': word(24, 0xffffffff),
            'byte changed in stream 1': edit(x => { x[starts[0] + (a >> 1)] ^= 0x10; }),
            'byte changed in stream 2': edit(x => { x[starts[1] + (b >> 1)] ^= 0x10; }),
            'byte changed in stream 3': edit(x => { x[starts[2] + (c >> 1)] ^= 0x10; }),
            'sound zlib, stream 1 one byte short': rebuilt(0, s => s.subarray(1)),
            'sound zlib, stream 2 one byte long': rebuilt(1, s => Buffer.concat([s, Buffer.from([121])])),
            'sound zlib, a result byte of 250': rebuilt(1, s => { s[1000] = 250; return s; }),
            'sound zlib, one loss more than distances': rebuilt(1, s => { s[s.findIndex(v => v === 121)] = 120; return s; }),
            'sound zlib, one distance missing': rebuilt(2, s => s.subarray(1), lost - 1),
        };
        const probe = () => { // two men against each other: covered by any loaded table
            const board = boardOf(e);
            board.fill(0);
            board[20] = 1;
            board[9] = -1;
            return e.table_probe(0);
        };
        const chunked = (bytes, size) => { // the first 64 bytes one by one, to split the header
            let at = 0;
            return new ReadableStream({
                pull(out) {
                    if (at >= bytes.length) return out.close();
                    const next = at < 64 ? at + 1 : at + size;
                    out.enqueue(new Uint8Array(bytes.subarray(at, next)));
                    at = next;
                },
            });
        };
        let wrong = 0;
        const accepted = [];
        for (const [name, bytes] of Object.entries(cases)) {
            let why = '';
            await loadTable(e, chunked(bytes, 1 << 16)).catch(error => { why = error.message || String(error); });
            const value = probe();
            if (!why || value !== INVALID) { wrong++; accepted.push(name); }
            console.log(`  ${name}: ${why || 'ACCEPTED'}${value !== INVALID ? ' (table in use!)' : ''}`);
        }
        await loadTable(e, chunked(good, 4093));
        if (probe() === INVALID) wrong++;
        console.log(`damaged files: ${Object.keys(cases).length - accepted.length} of ${Object.keys(cases).length} refused with no table in use; ` +
            `the good file in odd-sized pieces then ${probe() === INVALID ? 'FAILED' : 'loaded'}; memory now ${e.memory.buffer.byteLength / 2 ** 20 | 0} MiB`);
        return wrong;
    },

    async speed(wasm, bin, npy) {
        const table = fullTable(npy), e = await instantiate(wasm);
        const MiB = () => (e.memory.buffer.byteLength / 2 ** 20).toFixed(1);
        const before = MiB();

        // 6 to 8 pieces, searched without and then with the table
        const roots = [], pick = random(99);
        while (roots.length < 24) {
            const board = new Int8Array(32), pieces = 6 + roots.length % 3;
            for (let k = 0; k < pieces;) {
                const s = pick(32), p = (k % 2 ? -1 : 1) * (pick(2) + 1);
                if (board[s] || (p === 1 && s < 4) || (p === -1 && s >= 28)) continue;
                board[s] = p;
                k++;
            }
            roots.push(board);
        }
        const net = readFileSync(new URL('./web/net.bin', import.meta.url));
        new Uint8Array(e.memory.buffer, e.net_ptr(), net.length).set(net);
        e.set_net(net.length);
        const search = () => {
            let nodes = 0, time = 0;
            for (const board of roots) {
                e.reset();
                boardOf(e).set(board);
                const start = performance.now();
                e.search(0, 60, 200000, 1e9);
                time += performance.now() - start;
                nodes += new Int32Array(e.memory.buffer, e.result_ptr(), 4)[3];
            }
            return `${Math.round(nodes / time).toLocaleString('en')} thousand positions per second`;
        };
        search(); // warm up
        const without = search();

        const finishTime = { ms: 0 };
        const timed = Object.assign({}, e, {
            table_finish(step) {
                const start = performance.now(), ok = e.table_finish(step);
                finishTime.ms = performance.now() - start;
                return ok;
            },
        });
        const start = performance.now();
        await loadTable(timed, fromFile(bin));
        const load = performance.now() - start;
        console.log(`load: ${(load / 1000).toFixed(2)} s, of which table_finish (marks and captures) ${(finishTime.ms / 1000).toFixed(2)} s`);
        console.log(`wasm memory: ${before} MiB before, ${MiB()} MiB after (${(MiB() - before).toFixed(1)} MiB for the table)`);

        const N = 500000, boards = new Int8Array(N * 32), at = i => boards.subarray(i * 32, i * 32 + 32);
        const run = kind => {
            const board = boardOf(e), views = Array.from({ length: N }, (_, i) => at(i));
            let sum = 0;
            const loop = call => {
                const from = performance.now();
                for (let i = 0; i < N; i++) {
                    board.set(views[i]);
                    sum += call();
                }
                return (performance.now() - from) * 1e6 / N;
            };
            let empty, full;
            for (let round = 0; round < 3; round++) { // the last round is the warm one
                empty = loop(() => e.net_room());
                full = loop(() => e.table_probe(kind));
            }
            return `${Math.max(full - empty, 0).toFixed(0)} ns (${(1000 / (full - empty)).toFixed(1)} million per second)`;
        };
        const kinds = {
            '2 to 4 pieces': [0, OFFSETS[5], () => true],
            '5 pieces, any': [OFFSETS[5], OFFSETS[6], () => true],
            '5 pieces, drawn': [OFFSETS[5], OFFSETS[6], v => v === 0],
            '5 pieces, lost': [OFFSETS[5], OFFSETS[6], v => v < 0],
            '5 pieces, won': [OFFSETS[5], OFFSETS[6], v => v > 0],
        };
        for (const [name, [lo, hi, wanted]] of Object.entries(kinds)) {
            const next = random(2024);
            for (let i = 0; i < N;) {
                const index = lo + next(hi - lo);
                if (table[index] === INVALID || !wanted(table[index])) continue;
                decode(index, at(i++));
            }
            console.log(`lookup, ${name}: value ${run(0)}${name.startsWith('5') ? `, result ${run(1)}` : ''}`);
        }
        console.log(`search with 6 to 8 pieces, without the table: ${without}; with it: ${search()}`);
        return 0;
    },
};

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
    const [mode, ...rest] = process.argv.slice(2);
    process.exit(await modes[mode](...rest) ? 1 : 0);
}
