// A thin wrapper around the compiled engine. Boards are 32 numbers seen by the side to move, which moves up:
// 1 my man, 2 my king, -1 and -2 theirs. Scores are in hundredths of a man for the side to move.
const FOREVER = 1e9, LONGEST = 512; // earlier positions the engine has room for
const REASONS = ['only', 'strongest', 'variety', 'steering', 'trap', 'umbrella', 'shot', 'sacrifice', 'combination', 'sen']; // style.rs

// The smallest module that uses a SIMD instruction: is it accepted?
export const hasSimd = () => WebAssembly.validate(new Uint8Array(
    [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]));

export async function load(wasm, net) {
    const { instance } = await WebAssembly.instantiate(wasm, { env: { now: () => performance.now() } });
    const e = instance.exports;
    // Made anew each time: when the engine's memory grows, older views of it are dead
    const view = (T, at, n) => new T(e.memory.buffer, at, n);
    const take = net => {
        const bytes = new Uint8Array(net.buffer ?? net, net.byteOffset ?? 0, net.byteLength);
        if (bytes.length > e.net_room()) throw new Error('The network does not fit this engine');
        view(Uint8Array, e.net_ptr(), bytes.length).set(bytes);
        if (!e.set_net(bytes.length)) throw new Error('The network does not fit this engine');
    };
    take(net);
    let six = true; // may whoever plays now use the endings with 6 pieces?
    const enter = (board, previous) => {
        previous = previous.slice(-LONGEST);
        const past = view(Int8Array, e.previous_ptr(), previous.length * 32);
        previous.forEach((p, i) => past.set(p, i * 32));
        view(Int8Array, e.board_ptr(), 32).set(board);
        return previous.length;
    };
    const result = () => {
        const [action, score, depth, nodes, reason, drop] = view(Int32Array, e.result_ptr(), 6);
        return { action, score, depth, nodes, reason: REASONS[reason], drop, after: Array.from(view(Int8Array, e.best_ptr(), 32)) };
    };
    return {
        exports: e,
        // From then on he plays perfectly with 5 pieces or fewer. Rejects if the file is damaged; he then goes on without it
        async loadTable(stream) { await loadTable(e, stream); e.reset(); },
        // Who wins with 6 pieces (engine/src/compact.rs), on top of that table and useless without it. Rejects if the file is damaged
        async loadSix(stream) { await loadSix(e, stream); if (six) e.reset(); },
        // Somebody else plays from now on, with this network. master: with the 6 pieces, and he judges the moves first and then chooses how
        // deep to look at each (LOOKS in engine/src/lib.rs); everybody else searches as always. Nothing is left of the searches before.
        // Throws if the network does not fit; then another one has to be given before the next search
        seat(net, master) {
            take(net);
            six = master;
            e.compact_use(master ? 1 : 0);
            e.look_first(master ? 1 : 0);
            e.reset();
        },
        reset: e.reset,
        evaluate(board) { enter(board, []); return e.evaluate_board(); },
        // previous: earlier positions, for repetitions
        search(board, { previous = [], depth = 60, nodes = FOREVER, ms = FOREVER } = {}) {
            e.search(enter(board, previous), depth, nodes, ms);
            return result();
        },
        // The move Trickster (or Master) likes. quiet: half-moves since the last capture or man's move.
        // keep: use what is left of earlier searches in the same game. seed 0: no chance involved.
        choose(board, { style = 'trickster', previous = [], quiet = previous.length, nodes = FOREVER, ms = FOREVER, keep = false, seed = 0 } = {}) {
            e.choose(style === 'trickster' ? 1 : 0, enter(board, previous), quiet, nodes, ms, keep ? 1 : 0, seed);
            return result();
        },
        // [{after, score}] for every move
        analyse(board, { previous = [], nodes = FOREVER, ms = FOREVER } = {}) {
            e.reset();
            const n = e.analyse(enter(board, previous), nodes, ms), scores = view(Int32Array, e.scores_ptr(), n), outs = view(Int8Array, e.outs_ptr(), n * 32);
            return Array.from(scores, (score, i) => ({ score, after: Array.from(outs.subarray(i * 32, i * 32 + 32)) }));
        },
    };
}

// ---------------------------------------------------------------- the endgame table (engine/src/table.rs)

const HEADER = 28; // magic, step, three stream lengths, length of the third stream unpacked

// Unpacks the file straight into the engine's memory, chunk by chunk. Rejects if anything is wrong with it, and the
// engine then has no table. Memory grows on the way: make every view of exports.memory.buffer again afterwards.
export async function loadTable(exports, stream) {
    const reader = stream.getReader();
    let rest = new Uint8Array(0);
    async function* take(length) { // the next `length` bytes of the file, in the pieces they arrive in
        while (length > 0) {
            if (!rest.length) {
                const { value, done } = await reader.read();
                if (done) throw new Error('The endgame table is cut short');
                rest = value;
                continue;
            }
            const part = rest.subarray(0, length);
            rest = rest.subarray(part.length);
            length -= part.length;
            yield part;
        }
    }
    async function unpack(which, packed, size) {
        const pointer = exports.table_alloc(which, size) >>> 0;
        if (!pointer) throw new Error('The endgame table has a wrong size, or there is no memory for it');
        const zip = new DecompressionStream('deflate'), writer = zip.writable.getWriter(), out = zip.readable.getReader();
        const feed = async () => {
            for await (const part of take(packed)) await writer.write(part);
            await writer.close();
        };
        const drain = async () => { // at the same time, or the unpacker stops taking input
            let at = 0;
            for (;;) {
                const { value, done } = await out.read();
                if (done) break;
                if (at + value.length > size) throw new Error('The endgame table is longer than it says');
                new Uint8Array(exports.memory.buffer, pointer + at, value.length).set(value);
                at += value.length;
            }
            if (at !== size) throw new Error('The endgame table is shorter than it says');
        };
        await Promise.all([feed(), drain()]);
    }
    try {
        const header = new Uint8Array(HEADER);
        let at = 0;
        for await (const part of take(HEADER)) {
            header.set(part, at);
            at += part.length;
        }
        if (String.fromCharCode(...header.subarray(0, 8)) !== 'MAKHOS5S') throw new Error('Not an endgame table');
        const [step, a, b, c, lost] = Array.from({ length: 5 }, (_, i) => new DataView(header.buffer).getUint32(8 + 4 * i, true));
        // the first two sizes are fixed: every 2 to 4 piece position, and five 5-piece results per byte
        await unpack(0, a, 9531136);
        await unpack(1, b, 41241805);
        await unpack(2, c, lost);
        if (rest.length || !(await reader.read()).done) throw new Error('The endgame table has bytes left over');
        if (!exports.table_finish(step)) throw new Error('The endgame table is damaged');
    } finally {
        reader.cancel().catch(() => {});
    }
}

// ---------------------------------------------------------------- who wins with 6 pieces (engine/src/compact.rs)

const HEAD = 32; // magic, number of blocks, bytes of weights and lengths, bytes of blocks, 0, checksum

// Straight into the engine's memory, as it arrives; the engine checks it at the end. Rejects if anything is wrong with it, and the
// engine then plays as without it. Memory grows here too
export async function loadSix(exports, stream) {
    const reader = stream.getReader();
    let head = new Uint8Array(0), size = 0, at = 0, pointer = 0;
    const put = part => {
        if (at + part.length > size) throw new Error('The 6-piece table has bytes left over');
        new Uint8Array(exports.memory.buffer, pointer + at, part.length).set(part);
        at += part.length;
    };
    try {
        for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            if (pointer) { put(value); continue; }
            const more = new Uint8Array(head.length + value.length);
            more.set(head);
            more.set(value, head.length);
            head = more;
            if (head.length < HEAD) continue;
            if (String.fromCharCode(...head.subarray(0, 8)) !== 'MAKHOS6C') throw new Error('Not a 6-piece table');
            const word = i => new DataView(head.buffer).getUint32(i, true);
            size = HEAD + word(12) + word(16);
            pointer = exports.compact_alloc(size) >>> 0;
            if (!pointer) throw new Error('The 6-piece table has a wrong size, or there is no memory for it');
            put(head);
        }
        if (!pointer || at !== size) throw new Error('The 6-piece table is cut short');
        if (!exports.compact_finish()) throw new Error('The 6-piece table is damaged');
    } catch (e) {
        exports.compact_alloc(0); // gives the room back
        throw e;
    } finally {
        reader.cancel().catch(() => {});
    }
}
