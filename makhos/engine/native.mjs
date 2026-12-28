// The native engine (engine/src/native.rs) for node: a process of its own that answers through pipes.
//     const e = await native(program, net, table5, folder of the 6-piece files, the compact file or null, threads = 1, look = false)
// look: judge the moves first, as Master does (kind + 16 in native.rs)
import { spawn } from 'node:child_process';

export async function native(program, net, table5, table6, threads = 1, look = false) {
    const child = spawn(program, [net, table5, ...(table6 ? [table6] : []), ...(threads > 1 ? [`--threads=${threads}`] : [])], { stdio: ['pipe', 'pipe', 'inherit'] });
    let have = Buffer.alloc(0), waiting = null, gone = null;
    const serve = () => {
        if (!waiting) return;
        const { bytes, resolve, reject } = waiting;
        if (have.length >= bytes) {
            waiting = null;
            resolve(have.subarray(0, bytes));
            have = have.subarray(bytes);
        } else if (gone) {
            waiting = null;
            reject(gone);
        }
    };
    const end = why => { gone ??= new Error(`the native engine has stopped: ${why}`); serve(); };
    child.stdout.on('data', part => { have = Buffer.concat([have, part]); serve(); });
    child.on('error', end).on('close', end);
    child.stdin.on('error', end);
    const read = bytes => new Promise((resolve, reject) => { waiting = { bytes, resolve, reject }; serve(); });
    const ask = (kind, board, { previous = [], depth = 60, nodes = 0 } = {}) => {
        previous = previous.slice(-512);
        const all = new Uint8Array(20 + 32 * (previous.length + 1));
        new Int32Array(all.buffer, 0, 5).set([kind + (look && kind === 4 ? 16 : 0), depth, nodes, previous.length, 0]); // 0: no time limit
        [board, ...previous].forEach((b, i) => new Int8Array(all.buffer, 20 + 32 * i, 32).set(b));
        child.stdin.write(all);
    };
    const nothing = new Array(32).fill(0);
    await read(4); // it has read the files
    return {
        async reset() { ask(2, nothing); await read(4); },
        async search(board, options) {
            ask(4, board, options);
            const said = await read(48), [action, score, depth, nodes] = [0, 4, 8, 12].map(i => said.readInt32LE(i));
            return { action, score, depth, nodes, after: Array.from(new Int8Array(said.subarray(16))) };
        },
        async wins(board) { ask(3, board); return Math.sign((await read(4)).readInt32LE(0)); },
        close() { child.stdin.end(); },
    };
}
