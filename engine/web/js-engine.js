// The same search in plain JavaScript, only to answer "is WebAssembly worth it?" (dev/bench.html, engine/check.py). Not published.
const WIN = 20000, DECIDED = 15000, MAX_PLY = 96, TT = 1 << 20, H = 512;
const DR = [-1, -1, 1, 1], DC = [-1, 1, -1, 1];
const STEP = new Int8Array(128).fill(-1);
for (let s = 0; s < 32; s++) for (let d = 0; d < 4; d++) {
    const r = s >> 2, c = (s & 3) * 2 + (r & 1 ? 0 : 1), nr = r + DR[d], nc = c + DC[d];
    if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) STEP[s * 4 + d] = nr * 4 + (nc >> 1);
}

export class JsEngine {
    constructor(net) {
        const b = net.buffer ? net.buffer.slice(net.byteOffset, net.byteOffset + net.byteLength) : net;
        let o = 0;
        const take = (T, n) => { const a = new T(b, o, n); o += a.byteLength; return a; };
        this.w1 = take(Int16Array, 128 * H); this.b1 = take(Int16Array, H); this.w2 = take(Int16Array, 16 * H);
        this.b2 = take(Int32Array, 16); this.w3 = take(Int32Array, 16); this.table = take(Int32Array, 128);
        this.zobrist = take(Int32Array, 320); // pairs: low, high
        this.a = new Int16Array(H);
        this.outs = Array.from({ length: MAX_PLY }, () => new Int8Array(256 * 32));
        this.acts = Array.from({ length: MAX_PLY }, () => new Int16Array(256));
        this.children = Array.from({ length: MAX_PLY + 1 }, () => new Int8Array(32));
        this.orders = Array.from({ length: MAX_PLY }, () => new Float64Array(256));
        this.stack = Array.from({ length: 24 }, () => new Int8Array(32));
        this.pathLow = new Int32Array(700); this.pathHigh = new Int32Array(700);
        this.reset();
    }
    reset() {
        this.low = new Int32Array(TT); this.high = new Int32Array(TT);
        this.scores = new Int16Array(TT); this.moves = new Int16Array(TT); this.depths = new Int8Array(TT); this.bounds = new Int8Array(TT);
    }
    jumps(cur, src, s, piece, depth, out, acts, n) {
        let found = false;
        if (!(piece === 1 && depth > 0 && s < 4)) for (let d = 0; d < (piece === 1 ? 2 : 4); d++) {
            let t = STEP[s * 4 + d];
            if (piece === 2) while (t >= 0 && cur[t] === 0) t = STEP[t * 4 + d];
            if (t < 0 || cur[t] >= 0) continue;
            const land = STEP[t * 4 + d];
            if (land < 0 || cur[land] !== 0) continue;
            found = true;
            const next = this.stack[depth];
            next.set(cur); next[s] = 0; next[t] = 0; next[land] = piece;
            n = this.jumps(next, src, land, piece, depth + 1, out, acts, n);
        }
        if (!found && depth > 0) {
            out.set(cur, n * 32);
            if (piece === 1 && s < 4) out[n * 32 + s] = 2;
            acts[n++] = src * 32 + s;
        }
        return n;
    }
    generate(b, out, acts) {
        let n = 0;
        for (let s = 0; s < 32; s++) if (b[s] > 0) n = this.jumps(b, s, s, b[s], 0, out, acts, n);
        if (n) return n;
        for (let s = 0; s < 32; s++) {
            const piece = b[s];
            if (piece <= 0) continue;
            for (let d = 0; d < (piece === 1 ? 2 : 4); d++) {
                let t = STEP[s * 4 + d];
                while (t >= 0 && b[t] === 0) {
                    out.set(b, n * 32); out[n * 32 + s] = 0; out[n * 32 + t] = piece === 1 && t < 4 ? 2 : piece;
                    acts[n++] = s * 32 + t;
                    if (piece === 1) break;
                    t = STEP[t * 4 + d];
                }
            }
        }
        return n;
    }
    evaluate(b) {
        const { a, w1, w2, table } = this;
        let full = 0, empty = 0, pieces = 0;
        a.set(this.b1);
        for (let i = 0; i < 32; i++) {
            const p = b[i];
            if (!p) continue;
            pieces++;
            const row = (p > 0 ? p - 1 : 1 - p) * 32 + i, q = p > 0 ? (p - 1) * 32 + i : (-p - 1) * 32 + 31 - i, sign = p > 0 ? 1 : -1;
            full += sign * table[q]; empty += sign * table[64 + q];
            for (let j = 0, k = row * H; j < H; j++, k++) a[j] += w1[k];
        }
        for (let j = 0; j < H; j++) a[j] = a[j] < 0 ? 0 : a[j] > 1024 ? 1024 : a[j];
        let extra = 0;
        for (let k = 0; k < 16; k++) {
            let t = this.b2[k];
            for (let j = 0, m = k * H; j < H; j++, m++) t = (t + a[j] * w2[m]) | 0;
            if (t > 0) extra += t * this.w3[k];
        }
        return Math.floor((full * pieces + empty * (16 - pieces) + 32768) / 65536) + Math.floor((100 * extra + 2147483648) / 4294967296);
    }
    hash(b, i) {
        let lo = 0, hi = 0;
        for (let s = 0; s < 32; s++) if (b[s]) { const z = (s * 5 + b[s] + 2) * 2; lo ^= this.zobrist[z]; hi ^= this.zobrist[z + 1]; }
        this.pathLow[i] = lo; this.pathHigh[i] = hi;
    }
    negamax(b, depth, alpha, beta, ply) {
        if (++this.nodes >= this.max || ((this.nodes & 255) === 0 && performance.now() >= this.end)) { this.stopped = true; return 0; }
        let pieces = 0, mine = 0;
        for (let i = 0; i < 32; i++) { if (b[i]) pieces++; if (b[i] > 0) mine++; }
        if (!mine) return -WIN + ply;
        const at = this.npath + ply;
        this.hash(b, at);
        const lo = this.pathLow[at], hi = this.pathHigh[at];
        if (ply) for (let i = at - 2; i >= 0; i -= 2) if (this.pathLow[i] === lo && this.pathHigh[i] === hi) return 0;
        const out = this.outs[ply], act = this.acts[ply], n = this.generate(b, out, act);
        if (!n) return -WIN + ply;
        let left = 0;
        for (let i = 0; i < 32; i++) if (out[i]) left++;
        const quiet = left === pieces;
        if ((depth <= 0 && quiet) || ply >= MAX_PLY - 1) return this.evaluate(b);
        if (depth < 0) depth = 0;
        const slot = lo & (TT - 1);
        let move = -1;
        if (this.low[slot] === lo && this.high[slot] === hi) {
            move = this.moves[slot];
            if (ply && this.depths[slot] >= depth) {
                let s = this.scores[slot];
                s = s > DECIDED ? s - ply : s < -DECIDED ? s + ply : s;
                const bound = this.bounds[slot];
                if (bound === 0 || (bound === 1 && s >= beta) || (bound === 2 && s <= alpha)) return s;
            }
        }
        const order = this.orders[ply], child = this.children[ply];
        for (let i = 0; i < n; i++) order[i] = act[i] === move ? 2 ** 60 : this.history[act[i]];
        let best = -WIN * 2, bestAct = act[0];
        const start = alpha;
        for (let k = 0; k < n; k++) {
            let i = 0;
            for (let j = 1; j < n; j++) if (order[j] > order[i]) i = j;
            order[i] = -1;
            for (let j = 0; j < 32; j++) child[j] = -out[i * 32 + 31 - j];
            const next = depth - (n > 1 ? 1 : 0);
            let cut = 0, s;
            if (quiet && depth >= 3 && k >= 2 && !(b[act[i] >> 5] === 1 && (act[i] & 31) < 8)) cut = 1 + (k >= 6 ? 1 : 0) + (depth >= 7 ? 1 : 0);
            if (k === 0) s = -this.negamax(child, next, -beta, -alpha, ply + 1);
            else {
                s = -this.negamax(child, Math.max(next - cut, 0), -alpha - 1, -alpha, ply + 1);
                if (cut && s > alpha && !this.stopped) s = -this.negamax(child, next, -alpha - 1, -alpha, ply + 1);
                if (alpha < s && s < beta && !this.stopped) s = -this.negamax(child, next, -beta, -alpha, ply + 1);
            }
            if (this.stopped) return 0;
            if (s > best) { best = s; bestAct = act[i]; if (!ply) this.action = bestAct; }
            if (s > alpha) alpha = s;
            if (alpha >= beta) { this.history[bestAct] += depth * depth + 1; break; }
        }
        this.low[slot] = lo; this.high[slot] = hi; this.moves[slot] = bestAct; this.depths[slot] = depth;
        this.scores[slot] = best > DECIDED ? best + ply : best < -DECIDED ? best - ply : best;
        this.bounds[slot] = best >= beta ? 1 : best <= start ? 2 : 0;
        return best;
    }
    search(position, { previous = [], depth = 60, nodes = 1e9, ms = 1e9 } = {}) {
        this.history = new Float64Array(1024);
        Object.assign(this, { nodes: 0, max: nodes, end: performance.now() + ms, stopped: false, npath: previous.length, action: -1 });
        previous.forEach((p, i) => this.hash(p, i));
        const b = Int8Array.from(position);
        let score = 0, reached = 0;
        for (let d = 1; d <= depth; d++) {
            const s = this.negamax(b, d, -WIN * 2, WIN * 2, 0);
            if (this.stopped) break;
            score = s; reached = d;
            if (Math.abs(s) > DECIDED && d >= WIN - Math.abs(s)) break;
        }
        return { action: this.action, score: score + 0, depth: reached, nodes: this.nodes };
    }
}
