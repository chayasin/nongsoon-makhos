//! The search of makhos/engine/alphabeta.py for the browser, with the network in integer maths.
//! Same move, score and depth as Python with the same integers (engine/check.py).
//! Everything is static memory of a single thread: JavaScript writes the inputs, calls `search`, reads the results.
#![allow(static_mut_refs)]

mod clock;
mod compact;
#[cfg(not(target_arch = "wasm32"))]
mod compact_make;
mod cool;
#[cfg(not(target_arch = "wasm32"))]
mod cores;
#[cfg(not(target_arch = "wasm32"))]
mod files;
mod finders;
#[cfg(not(target_arch = "wasm32"))]
mod games;
#[cfg(not(target_arch = "wasm32"))]
mod harvest;
#[cfg(not(target_arch = "wasm32"))]
mod native;
mod memory;
mod network;
#[cfg(not(target_arch = "wasm32"))]
mod prove;
mod style;
mod table;

use compact::Judged;
use memory::Entry;
pub(crate) use network::{evaluate, hash};
use table::Pos;

pub(crate) const WIN: i32 = 20000;
pub(crate) const DECIDED: i32 = 15000;
pub(crate) const MAX_PLY: usize = 96;
pub(crate) const MAX_MOVES: usize = 256;
const REDUCE_AFTER: usize = 2;
/// From this depth on every quiet move gets a first look, and how it compares with the best look decides how deep it is searched
const LOOK_FROM: i32 = 5;
const BEHIND: i32 = 20; // hundredths of a man
pub(crate) static mut LOOKS: bool = false; // in this search
static mut ASKED: bool = false; // look_first
pub(crate) const MAX_PREVIOUS: usize = 512;

pub(crate) type Board = [i8; 32];

static mut OUTS: [[Board; MAX_MOVES]; MAX_PLY] = [[[0; 32]; MAX_MOVES]; MAX_PLY];
static mut ACTS: [[i16; MAX_MOVES]; MAX_PLY] = [[0; MAX_MOVES]; MAX_PLY];
static mut HISTORY: [i64; 1024] = [0; 1024];
static mut PATH: [i64; MAX_PREVIOUS + MAX_PLY + 1] = [0; MAX_PREVIOUS + MAX_PLY + 1];
static mut SINCE: [usize; MAX_PLY + 1] = [0; MAX_PLY + 1]; // for every depth: the first place in PATH since a capture or a man's move
static mut BOARD: Board = [0; 32];
static mut PREVIOUS: [Board; MAX_PREVIOUS] = [[0; 32]; MAX_PREVIOUS];
static mut BEST: Board = [0; 32];
static mut RESULT: [i32; 6] = [0; 6]; // action (from choose: index of the move), score, depth, nodes, reason, score given up
static mut SCORES: [i32; MAX_MOVES] = [0; MAX_MOVES];
/// What a draw is worth to the side to move at the root, to the other side the opposite. 0 is the truth; the program can change it (native.rs).
/// Everything that is remembered counts only for the value it was found with, see `draw_key`
pub(crate) static mut DRAW: i32 = 0;
static mut S: Search = Search { nodes: 0, max_nodes: 0, end: 0.0, stopped: false, npath: 0, action: -1 };

struct Search {
    nodes: u32,
    max_nodes: u32,
    end: f64,
    stopped: bool,
    npath: usize,
    action: i16,
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    pub(crate) fn now() -> f64;
}
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::now;

/// The program of the native engine is built from this file too, see Cargo.toml
#[cfg(feature = "native")]
#[allow(dead_code)]
fn main() {
    native::main()
}

/// The processor may bring this from the slow memory meanwhile
pub(crate) fn fetch<T>(_at: *const T) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(_at as *const i8);
    }
}

// ---------------------------------------------------------------- rules

const DR: [i32; 4] = [-1, -1, 1, 1];
const DC: [i32; 4] = [-1, 1, -1, 1];

/// STEP[square][direction]: the next square, or -1
pub(crate) const STEP: [[i8; 4]; 32] = {
    let mut t = [[-1i8; 4]; 32];
    let mut s = 0;
    while s < 32 {
        let r = (s / 4) as i32;
        let c = ((s % 4) * 2 + (if r % 2 == 0 { 1 } else { 0 })) as i32;
        let mut d = 0;
        while d < 4 {
            let (nr, nc) = (r + DR[d], c + DC[d]);
            if nr >= 0 && nr < 8 && nc >= 0 && nc < 8 {
                t[s][d] = (nr * 4 + nc / 2) as i8;
            }
            d += 1;
        }
        s += 1;
    }
    t
};

fn jumps(cur: &Board, src: usize, s: usize, piece: i8, depth: u32, out: &mut [Board; MAX_MOVES], acts: &mut [i16; MAX_MOVES], n: &mut usize) {
    let mut found = false;
    if !(piece == 1 && depth > 0 && s < 4) {
        // promotion ends a man's turn
        for d in 0..if piece == 1 { 2 } else { 4 } {
            let mut t = STEP[s][d];
            if piece == 2 {
                while t >= 0 && cur[t as usize] == 0 {
                    t = STEP[t as usize][d];
                }
            }
            if t < 0 || cur[t as usize] >= 0 {
                continue;
            }
            let land = STEP[t as usize][d];
            if land < 0 || cur[land as usize] != 0 {
                continue;
            }
            found = true;
            let mut next = *cur;
            next[s] = 0;
            next[t as usize] = 0;
            next[land as usize] = piece;
            jumps(&next, src, land as usize, piece, depth + 1, out, acts, n);
        }
    }
    if !found && depth > 0 && *n < MAX_MOVES {
        out[*n] = *cur;
        if piece == 1 && s < 4 {
            out[*n][s] = 2;
        }
        acts[*n] = (src * 32 + s) as i16;
        *n += 1;
    }
}

pub(crate) fn generate(board: &Board, out: &mut [Board; MAX_MOVES], acts: &mut [i16; MAX_MOVES]) -> usize {
    let p = Pos::new(board);
    generate_from(board, p, p.can_capture(), out, acts)
}

/// captures: whether the side to move has one
fn generate_from(board: &Board, p: Pos, captures: bool, out: &mut [Board; MAX_MOVES], acts: &mut [i16; MAX_MOVES]) -> usize {
    let mut n = 0;
    let mut left = p.me;
    if captures {
        left = p.takers();
        while left != 0 {
            let s = left.trailing_zeros() as usize & 31;
            left &= left - 1;
            jumps(board, s, s, board[s], 0, out, acts, &mut n);
        }
        return n;
    }
    while left != 0 {
        let s = left.trailing_zeros() as usize & 31;
        left &= left - 1;
        let piece = board[s];
        for d in 0..if piece == 1 { 2 } else { 4 } {
            let mut t = STEP[s][d];
            while t >= 0 && board[t as usize] == 0 {
                let to = t as usize;
                out[n] = *board;
                out[n][s] = 0;
                out[n][to] = if piece == 1 && to < 4 { 2 } else { piece };
                acts[n] = (s * 32 + to) as i16;
                n += 1;
                if piece == 1 {
                    break;
                }
                t = STEP[to][d];
            }
        }
    }
    n
}

pub(crate) fn turned(b: &Board) -> Board {
    let mut t = [0; 32];
    for i in 0..32 {
        t[i] = -b[31 - i];
    }
    t
}

// ---------------------------------------------------------------- search

/// The first look is only for Master. A change forgets what the searches left: it was found in the other way
pub(crate) unsafe fn set_looks(yes: bool) {
    if LOOKS != yes {
        LOOKS = yes;
        reset();
    }
}

/// What Trickster never uses: he plays as he always did. It stays so until somebody else asks, because a change forgets
unsafe fn trickster(yes: bool) {
    set_looks(ASKED && !yes);
    compact::allow(!yes);
}

/// What a move seems worth before it is searched: the score of the position after it, for the side that moved
unsafe fn look(child: &Board, ply: usize) -> i32 {
    let key = hash(child);
    if let Some(entry) = memory::recall(key) {
        return -(entry.score as i32);
    }
    if let Some(score) = network::remembered(key) {
        return -score;
    }
    let position = Pos::new(child);
    if position.can_capture() {
        // a gift or an exchange: what is left after the best capture
        let (out, act) = (&mut OUTS[ply + 1], &mut ACTS[ply + 1]);
        let n = generate(child, out, act);
        return (0..n).map(|i| network::evaluate_at(&turned(&out[i]), ply)).min().unwrap_or(WIN);
    }
    if !position.can_move() {
        return WIN;
    }
    if position.pieces() <= 5 && table::ready() {
        return -table::value_of(position).signum() * WIN;
    }
    let score = network::evaluate_at(child, ply + 1);
    network::remember(key, score);
    -score
}

#[cfg(target_arch = "wasm32")]
fn stopped_outside() -> bool {
    false
}
#[cfg(not(target_arch = "wasm32"))]
use cores::stop as stopped_outside;

/// Under which key the score of a position is remembered. The same position may come up with the other side to move, seen turned around
#[inline(always)]
fn draw_key(key: i64, draw: i32) -> i64 {
    key ^ (draw as i64).wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// What the network says, but never exactly the value of a draw, so that the score of a search tells one
#[inline(always)]
fn outlook(score: i32, draw: i32) -> i32 {
    score + (draw != 0 && score == draw) as i32
}

unsafe fn negamax(board: &Board, depth: i32, mut alpha: i32, beta: i32, ply: usize) -> i32 {
    S.nodes += 1;
    if S.nodes >= S.max_nodes || (S.nodes & 255 == 0 && (now() >= S.end || stopped_outside())) {
        S.stopped = true;
        return 0;
    }
    let p = ply as i32;
    let draw = if ply % 2 == 0 { DRAW } else { -DRAW };
    let position = Pos::new(board);
    let pieces = position.pieces() as i32;
    if position.me == 0 {
        return -WIN + p;
    }
    if ply > 0 && pieces <= 5 && table::ready() {
        let v = table::value_of(position);
        if v == 0 {
            return draw;
        }
        if v != table::INVALID {
            return if v > 0 { WIN - p - v } else { -WIN + p + (-v - 1) };
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    if ply > 0 && pieces == 6 {
        if let Some(score) = files::score6(board, p) {
            return if score == 0 { draw } else { score };
        }
    }
    let mut won = 0; // 1 or -1: this ending with 6 pieces is won or lost, but the search has to find out how
    if ply > 0 && pieces == 6 && compact::in_use() {
        match compact::judge(board, p, depth) {
            Judged::Score(0) => return draw,
            Judged::Score(score) => return score,
            Judged::Won(sign) => won = sign,
            Judged::Unknown => {}
        }
    }

    let key = hash(board);
    memory::fetch(draw_key(key, draw));
    if ply > 0 {
        let mut i = (S.npath + ply) as i32 - 2;
        while i >= SINCE[ply] as i32 {
            if PATH[i as usize] == key {
                return draw;
            }
            i -= 2;
        }
    }
    PATH[S.npath + ply] = key;

    if depth <= 0 {
        if let Some(score) = network::remembered(key) {
            return outlook(compact::won_score(won, score), draw); // it was quiet and had a move then, so it is and has now
        }
    }

    // Most positions of a search end here: no need for their moves, only for whether there are any
    let quiet = !position.can_capture();
    if depth <= 0 && ply < MAX_PLY - 1 && quiet {
        if !position.can_move() {
            return -WIN + p;
        }
        let score = network::evaluate_at(board, ply);
        network::remember(key, score);
        return outlook(compact::won_score(won, score), draw);
    }

    let (out, act) = (&mut OUTS[ply], &mut ACTS[ply]);
    let n = generate_from(board, position, !quiet, out, act);
    if n == 0 {
        return -WIN + p;
    }
    if ply >= MAX_PLY - 1 {
        let score = network::evaluate_at(board, ply);
        if quiet {
            network::remember(key, score);
        }
        return outlook(compact::won_score(won, score), draw);
    }
    let depth = depth.max(0);
    #[cfg(not(target_arch = "wasm32"))]
    let before = S.nodes;

    let key = draw_key(key, draw);
    let mut tt_move = -1;
    if let Some(entry) = memory::recall(key) {
        tt_move = entry.act;
        if ply > 0 && entry.depth as i32 >= depth {
            let s = entry.score as i32;
            let s = if s > DECIDED { s - p } else if s < -DECIDED { s + p } else { s };
            if entry.bound == 0 || (entry.bound == 1 && s >= beta) || (entry.bound == 2 && s <= alpha) {
                return s;
            }
        }
    }

    // Room for the most moves there can be, but only as many as there are get a value: to clear all took time at every position
    let mut room = [const { core::mem::MaybeUninit::<i64>::uninit() }; MAX_MOVES];
    for i in 0..n {
        room[i].write(if act[i] == tt_move { 1 << 60 } else { HISTORY[act[i] as usize] });
    }
    let order = core::slice::from_raw_parts_mut(room.as_mut_ptr() as *mut i64, n);
    let looked = LOOKS && quiet && depth >= LOOK_FROM && n > REDUCE_AFTER;
    let mut looks = [const { core::mem::MaybeUninit::<i32>::uninit() }; MAX_MOVES]; // only written and read if `looked`
    let mut best_look = i32::MIN;
    if looked {
        for i in 0..n {
            best_look = best_look.max(looks[i].write(look(&turned(&out[i]), ply)).to_owned());
        }
    }
    let (mut best, mut best_act, start_alpha) = (-WIN * 2, act[0], alpha);
    for k in 0..n {
        let mut i = 0;
        for j in 1..n {
            if order[j] > order[i] {
                i = j;
            }
        }
        order[i] = -1;
        let child = turned(&out[i]);
        SINCE[ply + 1] = if quiet && board[act[i] as usize / 32] == 2 { SINCE[ply] } else { S.npath + ply + 1 };
        let new_depth = depth - (n > 1) as i32; // a forced single reply costs no depth
        let mut cut = 0;
        if quiet && depth >= 3 && k >= REDUCE_AFTER {
            let (from, to) = (act[i] as usize / 32, act[i] % 32);
            if !(board[from] == 1 && to < 8) {
                cut = 1 + (k >= 6) as i32 + (depth >= 7) as i32;
                if looked {
                    let behind = best_look - looks[i].assume_init();
                    cut += (behind > BEHIND) as i32 + (behind > 3 * BEHIND) as i32 - (behind < BEHIND / 4) as i32;
                    cut = cut.clamp(0, new_depth - 1);
                }
            }
        }
        let mut s;
        if k == 0 {
            s = -negamax(&child, new_depth, -beta, -alpha, ply + 1);
        } else {
            s = -negamax(&child, (new_depth - cut).max(0), -alpha - 1, -alpha, ply + 1);
            if cut > 0 && s > alpha && !S.stopped {
                s = -negamax(&child, new_depth, -alpha - 1, -alpha, ply + 1);
            }
            if alpha < s && s < beta && !S.stopped {
                s = -negamax(&child, new_depth, -beta, -alpha, ply + 1);
            }
        }
        if S.stopped {
            return 0;
        }
        if s > best {
            best = s;
            best_act = act[i];
            if ply == 0 {
                S.action = best_act;
                BEST = out[i];
            }
        }
        alpha = alpha.max(s);
        if alpha >= beta {
            HISTORY[best_act as usize] += (depth * depth + 1) as i64;
            break;
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    if quiet && n > 1 && ply > 0 {
        harvest::keep(board, key, best, depth, S.nodes - before, ply, (best > start_alpha) as i32 - (best >= beta) as i32 * 2);
    }
    let stored = if best > DECIDED { best + p } else if best < -DECIDED { best - p } else { best };
    let bound = if best >= beta { 1 } else if best <= start_alpha { 2 } else { 0 };
    memory::store(key, Entry { score: stored as i16, act: best_act, depth: depth as i8, bound });
    best
}

// ---------------------------------------------------------------- for JavaScript

macro_rules! pointer {
    ($name:ident, $what:expr) => {
        #[no_mangle]
        pub extern "C" fn $name() -> *const u8 {
            core::ptr::addr_of!($what) as *const u8
        }
    };
}
pointer!(board_ptr, BOARD); // 32 int8, seen by the side to move
pointer!(previous_ptr, PREVIOUS); // earlier positions, 32 int8 each, oldest first, each seen by its side to move
pointer!(best_ptr, BEST); // the board after the best move, same view as BOARD
pointer!(scores_ptr, SCORES);
pointer!(outs_ptr, OUTS);
pointer!(result_ptr, RESULT); // 6 int32, see RESULT

/// Forget earlier searches
#[no_mangle]
pub extern "C" fn reset() {
    unsafe { memory::clear() }
    compact::forget();
}

#[no_mangle]
pub extern "C" fn evaluate_board() -> i32 {
    unsafe { evaluate(&BOARD) }
}

/// One search from `board`. previous: earlier positions, for repetitions; end: when to stop, on the clock of `now`
pub(crate) struct Found {
    pub action: i32,
    pub score: i32,
    pub depth: i32,
    pub nodes: u32,
    pub stopped: bool,
}

unsafe fn prepare(board: &Board, previous: &[Board], max_nodes: u32, end: f64) {
    let previous = &previous[previous.len().saturating_sub(MAX_PREVIOUS)..];
    for (i, b) in previous.iter().enumerate() {
        PATH[i] = hash(b);
    }
    clock::begin(board, previous);
    // Nothing older than the last capture or man's move can come back, so nobody needs to look there
    let root = Pos::new(board);
    let alike = |b: &Board| clock::same_phase(Pos::new(b), root) || clock::same_phase(Pos::new(b).turned(), root);
    SINCE[0] = previous.iter().position(alike).unwrap_or(previous.len());
    SINCE[1] = SINCE[0];
    compact::begin(board);
    HISTORY = [0; 1024];
    S = Search { nodes: 0, max_nodes, end, stopped: false, npath: previous.len(), action: -1 };
}

/// AlphaBeta.search; the board after the best move is left in BEST
pub(crate) unsafe fn best_move(board: &Board, previous: &[Board], max_depth: i32, max_nodes: u32, end: f64) -> Found {
    prepare(board, previous, max_nodes, end);
    let (mut score, mut reached) = (0, 0);
    BEST = [0; 32];
    #[cfg(not(target_arch = "wasm32"))]
    let first = 1 + cores::HELPER % 3; // helpers start deeper, or all would do the same
    #[cfg(target_arch = "wasm32")]
    let first = 1;
    for depth in first..=max_depth {
        let s = negamax(board, depth, -WIN * 2, WIN * 2, 0);
        if S.stopped {
            break;
        }
        score = s;
        reached = depth;
        if s.abs() > DECIDED && depth >= WIN - s.abs() {
            break;
        }
    }
    Found { action: S.action as i32, score, depth: reached, nodes: S.nodes, stopped: S.stopped }
}

/// AlphaBeta.analyse: the exact score of every move, all searched to the same depth. Depth 0: too few positions allowed
pub(crate) unsafe fn all_moves(board: &Board, outs: &[Board], previous: &[Board], max_nodes: u32, end: f64) -> (Vec<i32>, i32) {
    prepare(board, previous, max_nodes, end);
    PATH[S.npath] = hash(board);
    let (mut scores, mut reached) = (vec![0; outs.len()], 0);
    for depth in 1..=60 {
        let mut current = Vec::with_capacity(outs.len());
        for out in outs {
            current.push(-negamax(&turned(out), depth - 1, -WIN * 2, WIN * 2, 1));
            if S.stopped {
                return (scores, reached);
            }
        }
        scores = current;
        reached = depth;
        let least = scores.iter().map(|s| s.abs()).min().unwrap_or(0);
        if least > DECIDED && depth >= WIN - least {
            break;
        }
    }
    (scores, reached)
}

/// 1: from now on every quiet move gets a first look, and how it compares decides how deep it is searched. For Master;
/// 0, as at the start: everybody searches as always
#[no_mangle]
pub extern "C" fn look_first(yes: u32) {
    unsafe { ASKED = yes != 0 }
}

/// Stops at max_nodes or after `ms` milliseconds, whichever comes first
#[no_mangle]
pub extern "C" fn search(previous: usize, max_depth: i32, max_nodes: u32, ms: f64) {
    unsafe {
        trickster(false);
        let board = BOARD;
        let f = best_move(&board, &PREVIOUS[..previous.min(MAX_PREVIOUS)], max_depth, max_nodes, now() + ms);
        RESULT = [f.action, f.score, f.depth, f.nodes as i32, 0, 0];
    }
}

/// The score of every move, in the order of `generate`; returns how many. scores_ptr: int32, outs_ptr: the board after each
#[no_mangle]
pub extern "C" fn analyse(previous: usize, max_nodes: u32, ms: f64) -> usize {
    unsafe {
        trickster(false);
        let board = BOARD;
        let (outs, _) = style::moves(&board);
        let previous = &PREVIOUS[..previous.min(MAX_PREVIOUS)];
        let (mut scores, depth) = all_moves(&board, &outs, previous, max_nodes, now() + ms);
        if depth == 0 {
            scores = all_moves(&board, &outs, previous, 200_000, f64::INFINITY).0; // too little time even for one move
        }
        for (i, out) in outs.iter().enumerate() {
            SCORES[i] = scores[i];
            OUTS[0][i] = *out;
        }
        outs.len()
    }
}

/// A move in a style (0 Master, 1 Trickster), see style.rs. quiet: half-moves since the last capture or man's move.
/// keep: use what earlier searches of this game left. seed 0: always the first of several equal choices, for tests.
#[no_mangle]
pub extern "C" fn choose(style: i32, previous: usize, quiet: i32, nodes: u32, ms: f64, keep: i32, seed: u32) {
    unsafe {
        let board = BOARD;
        let previous = &PREVIOUS[..previous.min(MAX_PREVIOUS)];
        trickster(style == 1);
        let d = style::choose(&board, previous, quiet, style == 1, nodes, ms, keep != 0, seed);
        BEST = d.after;
        RESULT = [d.index as i32, d.score, d.depth, S.nodes as i32, d.reason as i32, d.drop];
    }
}
