//! The search for beauty: makhos/play/cool.py. Same numbers as Python (engine/cool_check.py).
//!
//! Three shortcuts that cannot change a number: whether a capture or any move exists is read from the board as bits
//! instead of generating the moves; a line that went over its limit is dropped at once, as its result is never used; and the
//! memory is kept between calls (the cache is emptied).
use crate::{evaluate, generate, hash, jumps, turned, Board, MAX_MOVES, STEP};

const DEPTH: usize = 40; // half-moves of buffers
const LINE: usize = 12; // half-moves of one trick
const OFFERS: i32 = 4; // sacrifices in one trick
const LIMIT: i32 = 3000; // positions looked at for the tricks of one board
const DISCOUNT: f64 = 0.85; // beauty one turn later counts this much
const NATURAL: f64 = 25.0; // an answer this much worse at a glance is e times less likely
const OURS: usize = 4; // moves followed on each side
const THEIRS: usize = 5;
const CLOSE: i32 = 25; // and ours may look at most this much worse than the best
const SLACK: i32 = 25; // the position after a trick may be scored this much lower than before it
const BITS: u32 = 16;
const KING_VALUE: i32 = 3; // in men
const MAX_PIECES: usize = 5; // of the endgame table

/// The moves of one half-move. A slice of these starts at the current half-move; its length says how deep we are.
struct Ply {
    out: [Board; MAX_MOVES],
    acts: [i16; MAX_MOVES],
}

// Allocated at the first call, then reused
static mut PLIES: Vec<Ply> = Vec::new();
static mut CACHE: Vec<(i64, f64)> = Vec::new(); // key, value

unsafe fn plies() -> &'static mut [Ply] {
    if PLIES.is_empty() {
        PLIES = (0..DEPTH).map(|_| Ply { out: [[0; 32]; MAX_MOVES], acts: [0; MAX_MOVES] }).collect();
    }
    &mut PLIES
}

// ---------------------------------------------------------------- the board as bits
// Most positions here are only asked whether there is a capture or a move; 32 bits answer that much faster.

/// One bit per square
struct Bits {
    empty: u32,
    men: u32,   // mine
    kings: u32, // mine
    theirs: u32,
}

#[cfg(target_feature = "simd128")]
fn bits(board: &Board) -> Bits {
    use core::arch::wasm32::*;
    unsafe {
        let (low, high) = (v128_load(board.as_ptr() as *const v128), v128_load(board[16..].as_ptr() as *const v128));
        let equal = |x: i8| i8x16_bitmask(i8x16_eq(low, i8x16_splat(x))) as u32 | (i8x16_bitmask(i8x16_eq(high, i8x16_splat(x))) as u32) << 16;
        let negative = i8x16_bitmask(low) as u32 | (i8x16_bitmask(high) as u32) << 16;
        Bits { empty: equal(0), men: equal(1), kings: equal(2), theirs: negative }
    }
}

#[cfg(not(target_feature = "simd128"))]
fn bits(board: &Board) -> Bits {
    let mut b = Bits { empty: 0, men: 0, kings: 0, theirs: 0 };
    for (s, &p) in board.iter().enumerate() {
        b.empty |= ((p == 0) as u32) << s;
        b.men |= ((p == 1) as u32) << s;
        b.kings |= ((p == 2) as u32) << s;
        b.theirs |= ((p < 0) as u32) << s;
    }
    b
}

/// For one direction: the squares that have a neighbour (`step`) or two (`jump`), and how much the square number
/// changes on the way there. The way to the neighbour differs between even and odd rows.
#[derive(Clone, Copy)]
struct Direction {
    step: [(u32, i32); 2], // even rows, odd rows
    jump: (u32, i32),
}

const DIRECTIONS: [Direction; 4] = {
    let mut all = [Direction { step: [(0, 0); 2], jump: (0, 0) }; 4];
    let mut d = 0;
    while d < 4 {
        let mut s = 0;
        while s < 32 {
            let t = STEP[s][d];
            if t >= 0 {
                let row = (s / 4) % 2;
                all[d].step[row] = (all[d].step[row].0 | 1 << s, t as i32 - s as i32);
                let land = STEP[t as usize][d];
                if land >= 0 {
                    all[d].jump = (all[d].jump.0 | 1 << s, land as i32 - s as i32);
                }
            }
            s += 1;
        }
        d += 1;
    }
    all
};

/// The squares s for which s + by is in `set`
fn behind(set: u32, by: i32) -> u32 {
    if by > 0 {
        set >> by
    } else {
        set << -by
    }
}

/// The squares that have a neighbour in direction d which is in `set`
fn next_to(set: u32, d: &Direction) -> u32 {
    behind(set, d.step[0].1) & d.step[0].0 | behind(set, d.step[1].1) & d.step[1].0
}

/// My pieces that can capture
fn capturers(b: &Bits) -> u32 {
    let mut found = 0;
    for d in &DIRECTIONS[..2] {
        found |= b.men & next_to(b.theirs, d) & behind(b.empty, d.jump.1) & d.jump.0;
    }
    let mut kings = b.kings;
    while kings != 0 {
        let s = kings.trailing_zeros() as usize;
        kings &= kings - 1;
        for d in 0..4 {
            let mut t = STEP[s][d];
            while t >= 0 && b.empty >> t & 1 != 0 {
                t = STEP[t as usize][d];
            }
            if t >= 0 && b.theirs >> t & 1 != 0 {
                let land = STEP[t as usize][d];
                if land >= 0 && b.empty >> land & 1 != 0 {
                    found |= 1 << s;
                }
            }
        }
    }
    found
}

/// Whether the side to move has a capture, so has to take
fn can_capture(board: &Board) -> bool {
    capturers(&bits(board)) != 0
}

/// Whether there is a move that takes nothing
fn can_step(b: &Bits) -> bool {
    let mut found = 0;
    for (i, d) in DIRECTIONS.iter().enumerate() {
        found |= (b.kings | if i < 2 { b.men } else { 0 }) & next_to(b.empty, d);
    }
    found != 0
}

/// lib.rs generate, the same moves in the same order; looks for captures only from the pieces that have one
fn moves(board: &Board, capturing: u32, ply: &mut Ply) -> usize {
    let mut n = 0;
    let mut from = capturing;
    while from != 0 {
        let s = from.trailing_zeros() as usize;
        from &= from - 1;
        jumps(board, s, s, board[s], 0, &mut ply.out, &mut ply.acts, &mut n);
    }
    if capturing != 0 {
        return n;
    }
    for s in 0..32 {
        let piece = board[s];
        if piece <= 0 {
            continue;
        }
        for d in 0..if piece == 1 { 2 } else { 4 } {
            let mut t = STEP[s][d];
            while t >= 0 && board[t as usize] == 0 {
                let to = t as usize;
                ply.out[n] = *board;
                ply.out[n][s] = 0;
                ply.out[n][to] = if piece == 1 && to < 4 { 2 } else { piece };
                ply.acts[n] = (s * 32 + to) as i16;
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

/// (their pieces, material for the side to move)
fn count(board: &Board) -> (i32, i32) {
    let (mut theirs, mut material) = (0, 0);
    for &p in board {
        if p > 0 {
            material += if p == 1 { 1 } else { KING_VALUE };
        } else if p < 0 {
            theirs += 1;
            material -= if p == -1 { 1 } else { KING_VALUE };
        }
    }
    (theirs, material)
}

fn crowned(before: &Board, after: &Board) -> bool {
    let kings = |b: &Board| b.iter().filter(|&&p| p == 2).count();
    kings(after) > kings(before)
}

/// What stays the same through one trick
struct Trick {
    start: i32, // our material before it
    floor: i32, // the lowest evaluation it may end in
    left: i32,  // positions it may still look at
}

#[derive(Clone, Copy)]
struct State {
    given: i32,
    big: i32,
    king: i32, // square, seen by us, of a king they made by capturing in this line, or -1
    caught: bool,
    offers: i32,
}

/// Worth of a finished line for us: beauty if it cost neither material nor the position, else how much it cost.
fn end(board: &Board, mine: bool, net: i32, s: State, trick: &Trick) -> f64 {
    if net < 0 {
        return -100.0 + net as f64;
    }
    if s.given != 0 {
        let v = unsafe { evaluate(board) };
        if (if mine { v } else { -v }) < trick.floor {
            return -50.0;
        }
    }
    if s.given == 0 || (s.big < 2 && !s.caught) {
        return 0.0;
    }
    beauty(s)
}

fn beauty(s: State) -> f64 {
    2.0 * (s.big - 1).max(0) as f64 + s.given as f64 + if s.caught { 4.0 } else { 0.0 }
}

/// Minimax over offers and captures
fn line(board: &Board, mine: bool, s: State, plies: &mut [Ply], trick: &mut Trick) -> f64 {
    trick.left -= 1;
    if trick.left < 0 {
        return 0.0; // the whole trick is thrown away
    }
    let (theirs, material) = count(board);
    let net = (if mine { material } else { -material }) - trick.start;
    if plies.len() <= 1 {
        return end(board, mine, net, s, trick);
    }
    let b = bits(board);
    let capturing = capturers(&b);
    let captures = capturing != 0;
    if !captures {
        if !can_step(&b) {
            return if mine { -200.0 } else { 5.0 + beauty(s) };
        }
        if !mine || s.offers == 0 {
            return end(board, mine, net, s, trick);
        }
    }
    let (here, deeper) = plies.split_first_mut().unwrap();
    let n = moves(board, capturing, here);
    let takes = if captures { theirs - count(&here.out[0]).0 } else { 0 };
    if mine {
        let mut best = if takes != 0 { -1000.0 } else { end(board, mine, net, s, trick) }; // without a capture we may stop here
        for out in &here.out[..n] {
            let took = if takes != 0 { theirs - count(out).0 } else { 0 };
            let child = turned(out);
            if takes == 0 && !can_capture(&child) {
                continue;
            }
            let hit = s.king >= 0 && out[s.king as usize] == 0;
            let next = State {
                big: s.big.max(took),
                king: if hit { -1 } else { s.king },
                caught: s.caught || hit,
                offers: s.offers - (takes == 0) as i32,
                ..s
            };
            let v = line(&child, false, next, deeper, trick);
            if trick.left < 0 {
                return 0.0;
            }
            if v > best {
                best = v;
            }
        }
        return best;
    }
    let mut worst = 1000.0;
    for out in &here.out[..n] {
        let mut now = s.king;
        let moved = s.king >= 0 && out[31 - s.king as usize] != 2;
        if s.king < 0 || moved {
            for j in 0..32 {
                if out[j] == 2 && board[j] != 2 && (moved || board[j] == 0) {
                    now = 31 - j as i32;
                }
            }
        }
        if now >= 0 && s.king < 0 && !crowned(board, out) {
            now = -1; // an old king that only moved
        }
        let took = theirs - count(out).0;
        let next = State { given: s.given + took, king: now, ..s };
        let v = line(&turned(out), true, next, deeper, trick);
        if trick.left < 0 {
            return 0.0;
        }
        if v < worst {
            worst = v;
        }
    }
    worst
}

/// Beauty of every move (0: no trick) into found; returns the number of moves and the best beauty.
/// Nothing when we have to capture.
fn tricks_into(board: &Board, plies: &mut [Ply], found: &mut [f64; MAX_MOVES]) -> (usize, f64) {
    let (here, deeper) = plies.split_first_mut().unwrap();
    let n = generate(board, &mut here.out, &mut here.acts);
    found.fill(0.0);
    let (theirs, start) = count(board);
    if n < 2 || count(&here.out[0]).0 < theirs {
        return (n, 0.0);
    }
    let mut best = 0.0;
    let floor = unsafe { evaluate(board) } - SLACK;
    for i in 0..n {
        let child = turned(&here.out[i]);
        if can_capture(&child) {
            let promoted = if crowned(board, &here.out[i]) { KING_VALUE - 1 } else { 0 };
            let mut trick = Trick { start: start + promoted, floor, left: LIMIT };
            let first = State { given: 0, big: 0, king: -1, caught: false, offers: OFFERS - 1 };
            let v = line(&child, false, first, deeper, &mut trick);
            if trick.left >= 0 && v > 0.0 {
                found[i] = v;
                if v > best {
                    best = v;
                }
            }
        }
    }
    (n, best)
}

/// Score with captures played out
fn glance(board: &Board, mut alpha: i32, beta: i32, plies: &mut [Ply]) -> i32 {
    let b = bits(board);
    let capturing = capturers(&b);
    if capturing == 0 {
        return if can_step(&b) { unsafe { evaluate(board) } } else { -20000 };
    }
    if plies.len() <= 1 {
        return unsafe { evaluate(board) };
    }
    let (here, deeper) = plies.split_first_mut().unwrap();
    let n = moves(board, capturing, here);
    for out in &here.out[..n] {
        alpha = alpha.max(-glance(&turned(out), -beta, -alpha, deeper));
        if alpha >= beta {
            break;
        }
    }
    alpha
}

/// np.argsort(-scores) as numba does it (numba/misc/quicksort.py): equal scores must come out in the same order,
/// which is the order of the moves only up to 15 of them.
fn argsort(scores: &[i32], order: &mut [u16; MAX_MOVES]) {
    // "a comes before b"
    let lt = |a: i32, b: i32| a > b;
    for i in 0..scores.len() {
        order[i] = i as u16;
    }
    if scores.len() < 2 {
        return;
    }
    let get = |order: &[u16; MAX_MOVES], i: isize| scores[order[i as usize] as usize];
    let mut stack = [(0isize, 0isize); 100];
    stack[0] = (0, scores.len() as isize - 1);
    let mut top = 1;
    while top > 0 {
        top -= 1;
        let (mut low, mut high) = stack[top];
        while high - low >= 15 {
            let mid = (low + high) >> 1;
            let (l, m, h) = (low as usize, mid as usize, high as usize);
            if lt(get(order, mid), get(order, low)) {
                order.swap(l, m);
            }
            if lt(get(order, high), get(order, mid)) {
                order.swap(h, m);
            }
            if lt(get(order, mid), get(order, low)) {
                order.swap(l, m);
            }
            let pivot = get(order, mid);
            order.swap(h, m);
            let (mut i, mut j) = (low, high - 1);
            loop {
                while i < high && lt(get(order, i), pivot) {
                    i += 1;
                }
                while j >= low && lt(pivot, get(order, j)) {
                    j -= 1;
                }
                if i >= j {
                    break;
                }
                order.swap(i as usize, j as usize);
                i += 1;
                j -= 1;
            }
            order.swap(i as usize, h);
            // the larger part waits
            if high - i > i - low {
                if high > i {
                    stack[top] = (i + 1, high);
                    top += 1;
                }
                high = i - 1;
            } else {
                if i > low {
                    stack[top] = (low, i - 1);
                    top += 1;
                }
                low = i + 1;
            }
        }
        for i in low + 1..=high {
            let k = order[i as usize];
            let v = scores[k as usize];
            let mut j = i;
            while j > low && lt(v, get(order, j - 1)) {
                order[j as usize] = order[j as usize - 1];
                j -= 1;
            }
            order[j as usize] = k;
        }
    }
}

/// Beauty to be expected from here; board seen by the side to move
fn expect(board: &Board, mine: bool, turns: i32, plies: &mut [Ply], cache: &mut [(i64, f64)]) -> f64 {
    let pieces = board.iter().filter(|&&p| p != 0).count();
    if pieces <= MAX_PIECES || plies.len() <= LINE + 2 {
        return 0.0; // played exactly from there
    }
    let mix = (turns as i64 * 2 + mine as i64 + 1).wrapping_mul(0x5851F42D4C957F2D);
    let key = unsafe { hash(board) } ^ mix;
    let slot = key as usize & (cache.len() - 1);
    if cache[slot].0 == key {
        return cache[slot].1;
    }
    let mut result = 0.0;
    if mine {
        result = tricks_into(board, plies, &mut [0.0; MAX_MOVES]).1;
    }
    if result == 0.0 && turns > 0 {
        let (here, deeper) = plies.split_first_mut().unwrap();
        let n = generate(board, &mut here.out, &mut here.acts);
        let mut scores = [0; MAX_MOVES];
        for i in 0..n {
            scores[i] = -glance(&turned(&here.out[i]), -30000, 30000, deeper);
        }
        let mut order = [0; MAX_MOVES];
        argsort(&scores[..n], &mut order);
        let top = scores[order[0] as usize];
        if mine {
            for &i in &order[..n.min(OURS)] {
                if scores[i as usize] >= top - CLOSE {
                    let v = DISCOUNT * expect(&turned(&here.out[i as usize]), false, turns - 1, deeper, cache);
                    if v > result {
                        result = v;
                    }
                }
            }
        } else if n > 0 {
            let natural = |score: i32| ((score - top) as f64 / NATURAL).exp();
            let mut total = 0.0;
            for &score in &scores[..n] {
                total += natural(score);
            }
            for &i in &order[..n.min(THEIRS)] {
                let p = natural(scores[i as usize]) / total;
                if p > 0.03 {
                    result += p * expect(&turned(&here.out[i as usize]), true, turns, deeper, cache);
                }
            }
        }
    }
    cache[slot] = (key, result);
    result
}

/// cool.tricks: beauty of each move, in the order of `generate`
pub fn tricks(board: &Board) -> Vec<f64> {
    let mut found = [0.0; MAX_MOVES];
    let (n, _) = tricks_into(board, unsafe { plies() }, &mut found);
    found[..n].to_vec()
}

/// cool.expected: beauty to be expected after each of our moves, given as boards after the move in our view
pub fn expected(outs: &[Board], turns: i32) -> Vec<f64> {
    unsafe {
        if CACHE.is_empty() {
            CACHE = vec![(0, 0.0); 1 << BITS];
        } else {
            CACHE.fill((0, 0.0)); // it lives for one call, as in Python
        }
        let plies = plies();
        outs.iter().map(|out| expect(&turned(out), false, turns - 1, plies, &mut CACHE)).collect()
    }
}

// ---------------------------------------------------------------- for cool_check.mjs

static mut IN: [Board; MAX_MOVES] = [[0; 32]; MAX_MOVES];
static mut OUT: [f64; MAX_MOVES] = [0.0; MAX_MOVES];

#[no_mangle]
pub extern "C" fn cool_in_ptr() -> *const u8 {
    core::ptr::addr_of!(IN) as *const u8
}

#[no_mangle]
pub extern "C" fn cool_out_ptr() -> *const u8 {
    core::ptr::addr_of!(OUT) as *const u8
}

/// tricks() of the first board in IN; returns how many numbers are in OUT
#[no_mangle]
pub extern "C" fn cool_tricks() -> usize {
    unsafe {
        let v = tricks(&IN[0]);
        OUT[..v.len()].copy_from_slice(&v);
        v.len()
    }
}

/// expected() of the first n boards in IN
#[no_mangle]
pub extern "C" fn cool_expected(n: usize, turns: i32) {
    unsafe {
        let v = expected(&IN[..n], turns);
        OUT[..n].copy_from_slice(&v);
    }
}

/// argsort of the first n bytes of IN as scores, highest first
#[no_mangle]
pub extern "C" fn cool_argsort(n: usize) {
    unsafe {
        let mut scores = [0; MAX_MOVES];
        for i in 0..n {
            scores[i] = IN[i / 32][i % 32] as i32;
        }
        let mut order = [0; MAX_MOVES];
        argsort(&scores[..n], &mut order);
        for i in 0..n {
            OUT[i] = order[i] as f64;
        }
    }
}

#[no_mangle]
pub extern "C" fn cool_exp(x: f64) -> f64 {
    x.exp()
}
