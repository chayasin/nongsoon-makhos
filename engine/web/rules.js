// The rules of Makhos, as in makhos/engine/rules.py. A board is 32 numbers seen by the side to move, which moves up:
// 1 my man, 2 my king, -1 and -2 theirs. Square 0 is the top left dark square.
export const START = [...Array(8).fill(-1), ...Array(16).fill(0), ...Array(8).fill(1)];
export const row = s => s >> 2;
export const col = s => (s & 3) * 2 + (row(s) % 2 ? 0 : 1);
export const turned = b => b.map((_, i) => 0 - b[31 - i]);
export const same = (a, b) => a.every((x, i) => x === b[i]);

const DIRECTIONS = [[-1, -1], [-1, 1], [1, -1], [1, 1]];
const step = (s, [dr, dc]) => {
    const r = row(s) + dr, c = col(s) + dc;
    return r >= 0 && r < 8 && c >= 0 && c < 8 ? r * 4 + (c >> 1) : -1;
};

function captures(board, piece, path, taken, found) {
    const s = path.at(-1);
    let more = false;
    if (!(piece === 1 && taken.length && row(s) === 0)) { // a man that becomes a king stops
        for (const d of DIRECTIONS.slice(0, piece === 1 ? 2 : 4)) {
            let t = step(s, d);
            if (piece === 2) while (t >= 0 && !board[t]) t = step(t, d);
            if (t < 0 || board[t] >= 0) continue;
            const land = step(t, d);
            if (land < 0 || board[land]) continue;
            more = true;
            const next = board.slice();
            next[s] = 0; next[t] = 0; next[land] = piece;
            captures(next, piece, [...path, land], [...taken, t], found);
        }
    }
    if (!more && taken.length) {
        const crowned = piece === 1 && row(s) === 0, after = board.slice();
        if (crowned) after[s] = 2;
        found.push({ path, taken, after, crowned, man: piece === 1 });
    }
}

// [{path: squares, taken: squares, after: board in the same view, crowned, man}]
export function legal(board) {
    const found = [];
    board.forEach((p, s) => { if (p > 0) captures(board, p, [s], [], found); });
    if (found.length) return found;
    board.forEach((p, s) => {
        if (p <= 0) return;
        for (const d of DIRECTIONS.slice(0, p === 1 ? 2 : 4)) {
            for (let t = step(s, d); t >= 0 && !board[t]; t = step(t, d)) {
                const crowned = p === 1 && row(t) === 0, after = board.slice();
                after[s] = 0; after[t] = crowned ? 2 : p;
                found.push({ path: [s, t], taken: [], after, crowned, man: p === 1 });
                if (p === 1) break;
            }
        }
    });
    return found;
}

export class Game {
    constructor(board = START) {
        this.board = board.slice();
        this.past = []; // positions since the last capture or man's move: only these can come back
        this.quiet = 0;
        this.ply = 0;
        this.moves = legal(this.board);
    }
    play(move) {
        if (move.taken.length || move.man) { this.past = []; this.quiet = 0; } else { this.past.push(this.board); this.quiet++; }
        this.board = turned(move.after);
        this.ply++;
        this.moves = legal(this.board);
    }
    // null while it goes on; 0 for a draw; -1 if the side to move has lost
    get over() {
        const seen = this.past.filter((b, i) => (this.past.length - i) % 2 === 0 && same(b, this.board)).length;
        if (this.quiet >= 50 || seen >= 2) return 0;
        return this.moves.length ? null : -1;
    }
}
