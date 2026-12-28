//! The small endgame table (makhos/engine/small_table.py, step 2) in the browser.
//! JavaScript asks for three buffers (table_alloc), unpacks the three streams of the file into them and calls
//! table_finish. Nothing is allocated before that, and nothing at all during a lookup.
//! Positions are bitboards here: one look at the 32 squares, then no more arrays.
use crate::{Board, STEP};

pub const INVALID: i32 = 127;

/// BINOM[n][k]: ways to choose k of n squares
const BINOM: [[usize; 6]; 33] = {
    let mut t = [[0; 6]; 33];
    let mut n = 0;
    while n <= 32 {
        t[n][0] = 1;
        let mut k = 1;
        while k < 6 && n > 0 {
            t[n][k] = t[n - 1][k - 1] + t[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    t
};
const SETS: usize = BINOM[32][5]; // sets of squares with 5 pieces
const POSITIONS: usize = SETS * 1024; // times the sets of pieces
/// Where the blocks of 2, 3 and 4 pieces start
const OFFSETS: [usize; 5] = [0, 0, 0, BINOM[32][2] * 16, BINOM[32][2] * 16 + BINOM[32][3] * 64];
const FEW_LEN: usize = OFFSETS[4] + BINOM[32][4] * 256;
const WDL_LEN: usize = (POSITIONS + 4) / 5;
const MARK: usize = 64; // bytes of results between two running counts of lost positions
const POW3: [u8; 5] = [1, 3, 9, 27, 81];
/// How many of the five results in a byte are losses
const LOSSES: [u8; 256] = {
    let mut t = [0; 256];
    let mut b = 0;
    while b < 256 {
        let (mut rest, mut i) = (b, 0);
        while i < 5 {
            t[b] += (rest % 3 == 0) as u8;
            rest /= 3;
            i += 1;
        }
        b += 1;
    }
    t
};
/// RAY[square][direction]: all squares that way
const RAY: [[u32; 4]; 32] = {
    let mut t = [[0; 4]; 32];
    let mut s = 0;
    while s < 32 {
        let mut d = 0;
        while d < 4 {
            let mut to = STEP[s][d];
            while to >= 0 {
                t[s][d] |= 1 << to;
                to = STEP[to as usize][d];
            }
            d += 1;
        }
        s += 1;
    }
    t
};

struct Table {
    few: Vec<i8>,    // 2 to 4 pieces, every value; all squares for one set of pieces, then the next set
    wdl: Vec<u8>,    // 5 pieces: results, five per byte (0 loss, 1 draw, 2 win)
    dist: Vec<u8>,   // half the plies of each lost entry of wdl
    marks: Vec<u32>, // lost entries before every MARK bytes of wdl, and in all
    ready: bool,
}

static mut T: Table = Table { few: Vec::new(), wdl: Vec::new(), dist: Vec::new(), marks: Vec::new(), ready: false };

fn table() -> &'static Table {
    unsafe { &T }
}

// ---------------------------------------------------------------- positions

/// Seen by the side to move, which moves towards square 0
#[derive(Clone, Copy)]
pub(crate) struct Pos {
    pub me: u32,
    pub opp: u32,
    pub kings: u32, // of both sides
}

impl Pos {
    #[cfg(target_feature = "simd128")]
    pub fn new(board: &Board) -> Pos {
        use core::arch::wasm32::*;
        let (low, high) = unsafe {
            let p = board.as_ptr() as *const v128;
            (v128_load(p), v128_load(p.add(1)))
        };
        let both = |a: v128, b: v128| i8x16_bitmask(a) as u32 | (i8x16_bitmask(b) as u32) << 16;
        let zero = i8x16_splat(0);
        let king = |v: v128| i8x16_eq(i8x16_abs(v), i8x16_splat(2));
        Pos {
            me: both(i8x16_gt(low, zero), i8x16_gt(high, zero)),
            opp: both(i8x16_lt(low, zero), i8x16_lt(high, zero)),
            kings: both(king(low), king(high)),
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub fn new(board: &Board) -> Pos {
        use core::arch::x86_64::*;
        // every x86-64 processor has SSE2
        unsafe {
            let p = board.as_ptr() as *const __m128i;
            let (low, high) = (_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)));
            let both = |a: __m128i, b: __m128i| _mm_movemask_epi8(a) as u32 | (_mm_movemask_epi8(b) as u32) << 16;
            let more = |v: __m128i, than: i8| _mm_cmpgt_epi8(v, _mm_set1_epi8(than));
            let less = |v: __m128i, than: i8| _mm_cmpgt_epi8(_mm_set1_epi8(than), v);
            let king = |v: __m128i| _mm_or_si128(more(v, 1), less(v, -1));
            Pos { me: both(more(low, 0), more(high, 0)), opp: both(less(low, 0), less(high, 0)), kings: both(king(low), king(high)) }
        }
    }

    #[cfg(not(any(target_feature = "simd128", target_arch = "x86_64")))]
    pub fn new(board: &Board) -> Pos {
        let (mut some, mut theirs, mut kings) = (0, 0, 0);
        for k in 0..4 {
            let mut eight = [0; 8];
            for i in 0..8 {
                eight[i] = board[8 * k + i] as u8;
            }
            let x = u64::from_le_bytes(eight);
            // The lowest bit of each byte, side by side. 1 is 01 in binary, 2 is 10, -1 ends with 11 and -2 with 10
            let bits = |x: u64| ((x & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32;
            some |= bits(x | x >> 1) << (8 * k);
            theirs |= bits(x >> 7) << (8 * k);
            kings |= bits(x >> 1 & !x) << (8 * k);
        }
        Pos { me: some & !theirs, opp: theirs, kings }
    }

    /// The same position seen by the other side
    pub fn turned(self) -> Pos {
        Pos { me: self.opp.reverse_bits(), opp: self.me.reverse_bits(), kings: self.kings.reverse_bits() }
    }

    pub fn pieces(self) -> u32 {
        (self.me | self.opp).count_ones()
    }

    /// Both sides have pieces and no man stands on its promotion row
    pub fn legal(self) -> bool {
        self.me != 0 && self.opp != 0 && self.me & !self.kings & 0x0000_000f == 0 && self.opp & !self.kings & 0xf000_0000 == 0
    }

    /// Rank of the set of squares, code of the set of pieces (as tablebase.index_of counts them)
    pub fn index(self) -> (usize, usize) {
        let (mut left, mut n, mut rank, mut code) = (self.me | self.opp, 0, 0, 0);
        while left != 0 {
            let s = left.trailing_zeros() as usize;
            left &= left - 1;
            n += 1;
            rank += BINOM[s][n];
            code = code * 4 + ((self.kings >> s & 1) | (self.opp >> s & 1) << 1) as usize;
        }
        (rank, code)
    }

    pub fn can_capture(self) -> bool {
        let empty = !(self.me | self.opp);
        let men = self.me & !self.kings;
        up_left(up_left(men) & self.opp) & empty != 0 || up_right(up_right(men) & self.opp) & empty != 0 || self.king_captures()
    }

    /// The men that can capture, and all kings
    pub fn takers(self) -> u32 {
        let empty = !(self.me | self.opp);
        let men = down_right(down_right(empty) & self.opp) | down_left(down_left(empty) & self.opp);
        self.me & (men | self.kings)
    }

    /// Whether there is a move that is no capture
    pub fn can_move(self) -> bool {
        let empty = !(self.me | self.opp);
        let kings = self.me & self.kings;
        (up_left(self.me) | up_right(self.me)) & empty != 0 || (down_left(kings) | down_right(kings)) & empty != 0
    }

    fn king_captures(self) -> bool {
        let empty = !(self.me | self.opp);
        let mut kings = self.me & self.kings;
        while kings != 0 {
            let s = kings.trailing_zeros() as usize;
            kings &= kings - 1;
            for d in 0..4 {
                if let Some(t) = first(s, d, self.me | self.opp) {
                    let land = STEP[t][d];
                    if self.opp >> t & 1 != 0 && land >= 0 && empty >> land & 1 != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// All men of a set one square forward. Rows alternate, so the two halves shift by different amounts.
fn up_left(x: u32) -> u32 {
    (x & 0x0f0f_0f0f) >> 4 | (x & 0xe0e0_e0e0) >> 5
}
fn down_left(x: u32) -> u32 {
    (x & 0x0f0f_0f0f) << 4 | (x & 0xe0e0_e0e0) << 3
}
fn down_right(x: u32) -> u32 {
    (x & 0x0707_0707) << 5 | (x & 0xf0f0_f0f0) << 4
}
fn up_right(x: u32) -> u32 {
    (x & 0x0707_0707) >> 3 | (x & 0xf0f0_f0f0) >> 4
}

/// The nearest piece from s in direction d
fn first(s: usize, d: usize, occupied: u32) -> Option<usize> {
    let hit = RAY[s][d] & occupied;
    if hit == 0 {
        None
    } else if d < 2 {
        Some(31 - hit.leading_zeros() as usize) // towards square 0: the highest number is nearest
    } else {
        Some(hit.trailing_zeros() as usize)
    }
}

// ---------------------------------------------------------------- lookups

/// 2 to 4 pieces
fn few(t: &Table, p: Pos) -> i32 {
    let n = p.pieces() as usize;
    let (rank, code) = p.index();
    t.few[OFFSETS[n] + code * BINOM[32][n] + rank] as i32
}

/// A position with a capture: the moves are forced and leave fewer pieces, so one step answers it
fn after_capture(t: &Table, p: Pos) -> i32 {
    let mut seen = Seen { win: INVALID, loss: 0, draw: false };
    let mut left = p.me;
    while left != 0 {
        let s = left.trailing_zeros() as usize;
        left &= left - 1;
        jumps(t, p, s, 0, &mut seen);
    }
    if seen.win < INVALID {
        seen.win
    } else if seen.draw {
        0
    } else {
        -(seen.loss + 2)
    }
}

struct Seen {
    win: i32,
    loss: i32,
    draw: bool,
}

/// Every complete capture by the piece on s, looked up as soon as it ends
fn jumps(t: &Table, p: Pos, s: usize, depth: u32, seen: &mut Seen) {
    let king = p.kings >> s & 1 != 0;
    let mut found = false;
    if king || depth == 0 || s >= 4 {
        // promotion ends a man's turn
        for d in 0..if king { 4 } else { 2 } {
            let near = if king { first(s, d, p.me | p.opp) } else { usize::try_from(STEP[s][d]).ok() };
            let Some(over) = near else { continue };
            let land = STEP[over][d];
            if p.opp >> over & 1 == 0 || land < 0 || (p.me | p.opp) >> land & 1 != 0 {
                continue;
            }
            found = true;
            let next = Pos {
                me: p.me ^ (1 << s) ^ (1 << land),
                opp: p.opp ^ (1 << over),
                kings: p.kings & !(1 << s) & !(1 << over) | (king as u32) << land,
            };
            jumps(t, next, land as usize, depth + 1, seen);
        }
    }
    if !found && depth > 0 {
        let mut done = p;
        if s < 4 {
            done.kings |= 1 << s;
        }
        let v = if done.opp == 0 { -1 } else { few(t, done.turned()) };
        if v < 0 {
            seen.win = seen.win.min(-v);
        } else if v == 0 {
            seen.draw = true;
        } else {
            seen.loss = seen.loss.max(v);
        }
    }
}

/// 5 pieces without a capture: the result, and where it is stored
fn quiet5(t: &Table, p: Pos) -> (i32, usize) {
    let (rank, code) = p.index();
    let i = code * SETS + rank;
    ((t.wdl[i / 5] / POW3[i % 5] % 3) as i32 - 1, i)
}

/// Plies until the loss stored at entry i. Its place among the distances is the number of losses before it,
/// counted from the nearer mark.
fn plies(t: &Table, i: usize) -> i32 {
    let (byte, digit) = (i / 5, i % 5);
    let start = byte / MARK;
    let count = |bytes: &[u8]| bytes.iter().map(|&b| LOSSES[b as usize] as u32).sum::<u32>();
    let mut rank = if byte % MARK < MARK / 2 || (start + 1) * MARK > t.wdl.len() {
        t.marks[start] + count(&t.wdl[start * MARK..byte])
    } else {
        t.marks[start + 1] - count(&t.wdl[byte..(start + 1) * MARK])
    };
    let mut rest = t.wdl[byte];
    for _ in 0..digit {
        rank += (rest % 3 == 0) as u32;
        rest /= 3;
    }
    t.dist[rank as usize] as i32 * 2
}

/// A won position stores no distance: it is one ply more than the quickest lost position it leads to
fn win_distance(t: &Table, p: Pos) -> i32 {
    let occupied = p.me | p.opp;
    let mut best = INVALID - 1;
    let mut left = p.me;
    while left != 0 {
        let s = left.trailing_zeros() as usize;
        left &= left - 1;
        let king = p.kings >> s & 1;
        for d in 0..if king != 0 { 4 } else { 2 } {
            let mut to = STEP[s][d];
            while to >= 0 && occupied >> to & 1 == 0 {
                let crowned = king | (to < 4) as u32;
                let child = Pos { me: p.me ^ (1 << s) ^ (1 << to), opp: p.opp, kings: p.kings & !(1 << s) | crowned << to }.turned();
                if child.can_capture() {
                    let v = after_capture(t, child);
                    if v < 0 {
                        best = best.min(-v);
                    }
                } else {
                    let (r, i) = quiet5(t, child);
                    if r < 0 {
                        best = best.min(plies(t, i) + 1);
                    }
                }
                if best == 1 {
                    return 1;
                }
                if king == 0 {
                    break;
                }
                to = STEP[to as usize][d];
            }
        }
    }
    best
}

/// A legal position with 2 to 5 pieces
fn lookup(t: &Table, p: Pos) -> i32 {
    #[cfg(not(target_arch = "wasm32"))]
    if crate::files::ready5() {
        return crate::files::lookup5(p);
    }
    if p.pieces() < 5 {
        few(t, p)
    } else if p.can_capture() {
        after_capture(t, p)
    } else {
        match quiet5(t, p) {
            (0, _) => 0,
            (r, i) if r < 0 => -(plies(t, i) + 1),
            _ => win_distance(t, p),
        }
    }
}

fn covered(p: Pos) -> bool {
    p.pieces() <= 5 && p.legal()
}

/// Whether the table has been loaded
pub fn ready() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    if crate::files::ready5() {
        return true;
    }
    table().ready
}

/// The number in the full Python table for a board with 2 to 5 pieces, seen by the side to move:
/// 0 draw, k > 0 wins in k plies, -(k+1) loses in k plies, INVALID for an impossible position.
pub fn value(board: &Board) -> i32 {
    value_of(Pos::new(board))
}

pub(crate) fn value_of(p: Pos) -> i32 {
    let t = table();
    if ready() && covered(p) { lookup(t, p) } else { INVALID }
}

/// The last answers of after_captures. The same positions come again and again, and each costs several looks into the slow memory
const ANSWERED: u32 = if cfg!(target_arch = "wasm32") { 14 } else { 16 };
static mut ANSWERS: [(Pos, i32); 1 << ANSWERED] = [(Pos { me: 0, opp: 0, kings: 0 }, 0); 1 << ANSWERED];

/// Who wins a position with 6 pieces and a capture: the best of what the captures lead to
pub(crate) fn after_captures(p: Pos) -> i32 {
    let mixed = (p.me as u64 | (p.opp as u64) << 32).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (p.kings as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    let answer = unsafe { &mut ANSWERS[(mixed >> 32) as usize & (ANSWERS.len() - 1)] };
    if (answer.0.me, answer.0.opp, answer.0.kings) != (p.me, p.opp, p.kings) {
        *answer = (p, count_captures(p));
    }
    answer.1
}

fn count_captures(p: Pos) -> i32 {
    let (mut best, mut left) = (-1, p.me);
    while left != 0 && best < 1 {
        let s = left.trailing_zeros() as usize;
        left &= left - 1;
        chain(p, s, 0, &mut best);
    }
    best
}

/// `jumps` for results: every complete capture by the piece on s
fn chain(p: Pos, s: usize, depth: u32, best: &mut i32) {
    let king = p.kings >> s & 1 != 0;
    let mut found = false;
    if king || depth == 0 || s >= 4 {
        for d in 0..if king { 4 } else { 2 } {
            let near = if king { first(s, d, p.me | p.opp) } else { usize::try_from(STEP[s][d]).ok() };
            let Some(over) = near else { continue };
            let land = STEP[over][d];
            if p.opp >> over & 1 == 0 || land < 0 || (p.me | p.opp) >> land & 1 != 0 {
                continue;
            }
            found = true;
            let next = Pos {
                me: p.me ^ (1 << s) ^ (1 << land),
                opp: p.opp ^ (1 << over),
                kings: p.kings & !(1 << s) & !(1 << over) | (king as u32) << land,
            };
            chain(next, land as usize, depth + 1, best);
        }
    }
    if !found && depth > 0 {
        let mut done = p;
        if s < 4 {
            done.kings |= 1 << s;
        }
        *best = (*best).max(if done.opp == 0 { 1 } else { -result_of(done.turned()) });
    }
}

/// Only who wins (1, 0 or -1; INVALID as above), without counting the plies of a 5-piece position
#[allow(dead_code)]
pub fn result(board: &Board) -> i32 {
    result_of(Pos::new(board))
}

fn result_of(p: Pos) -> i32 {
    let t = table();
    if !ready() || !covered(p) {
        return INVALID;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if crate::files::ready5() {
        return lookup(t, p).signum();
    }
    if p.pieces() < 5 {
        few(t, p).signum()
    } else if p.can_capture() {
        after_capture(t, p).signum()
    } else {
        quiet5(t, p).0
    }
}

/// tb.child_value: the value for the opponent of `out`, the board after my move in my view
pub fn child_value(out: &Board) -> i32 {
    let (t, p) = (table(), Pos::new(out).turned());
    if p.me == 0 {
        -1 // the opponent has nothing left
    } else if ready() && covered(p) {
        lookup(t, p)
    } else {
        INVALID
    }
}

// ---------------------------------------------------------------- loading

fn buffer<X: Clone + Default>(slot: &mut Vec<X>, len: usize) -> *mut u8 {
    *slot = Vec::new(); // free an earlier attempt first
    if slot.try_reserve_exact(len).is_err() {
        return core::ptr::null_mut();
    }
    slot.resize(len, X::default());
    slot.as_mut_ptr() as *mut u8
}

/// Room for stream `which` (0, 1, 2 in the order of the file), `bytes` long when unpacked. 0 if that size is wrong
/// or there is no memory. Memory may grow: every JavaScript view of it must be made again.
#[no_mangle]
pub extern "C" fn table_alloc(which: u32, bytes: usize) -> *mut u8 {
    let t = unsafe { &mut T };
    t.ready = false;
    match which {
        0 if bytes == FEW_LEN => buffer(&mut t.few, bytes),
        1 if bytes == WDL_LEN => buffer(&mut t.wdl, bytes),
        2 if bytes > 0 && bytes <= POSITIONS => buffer(&mut t.dist, bytes),
        _ => core::ptr::null_mut(),
    }
}

/// After the three buffers are filled: nonzero if the table is sound and in use
#[no_mangle]
pub extern "C" fn table_finish(step: u32) -> u32 {
    let t = unsafe { &mut T };
    t.ready = false;
    // only step 2 has exact distances
    if step != 2 || t.few.len() != FEW_LEN || t.wdl.len() != WDL_LEN || t.dist.is_empty() {
        return 0;
    }
    let blocks = WDL_LEN / MARK + 2;
    if t.marks.len() != blocks && buffer(&mut t.marks, blocks).is_null() {
        return 0;
    }
    let mut total = 0;
    for (i, chunk) in t.wdl.chunks(MARK).enumerate() {
        t.marks[i] = total;
        for &b in chunk {
            if b >= 243 {
                return 0;
            }
            total += LOSSES[b as usize] as u32;
        }
    }
    t.marks[blocks - 1] = total;
    if total as usize != t.dist.len() {
        return 0; // every lost entry must have its distance, so no lookup can run past the end
    }
    restore(t);
    t.ready = true;
    1
}

/// The file leaves out positions with a capture; fill them in, fewest pieces first
fn restore(t: &mut Table) {
    for n in 2..5 {
        let sets = BINOM[32][n];
        for code in 0..1usize << (2 * n) {
            let mut squares: u64 = (1 << n) - 1; // counting up through them is the order of their ranks
            for rank in 0..sets {
                let mut p = Pos { me: 0, opp: 0, kings: 0 };
                let mut left = squares as u32;
                for k in (0..n).rev() {
                    let bit = left & left.wrapping_neg();
                    left ^= bit;
                    let digit = code >> (2 * k);
                    if digit & 2 == 0 {
                        p.me |= bit;
                    } else {
                        p.opp |= bit;
                    }
                    if digit & 1 != 0 {
                        p.kings |= bit;
                    }
                }
                if p.legal() && p.can_capture() {
                    t.few[OFFSETS[n] + code * sets + rank] = after_capture(t, p) as i8;
                }
                let low = squares & squares.wrapping_neg();
                let carried = squares + low;
                squares = ((carried ^ squares) >> 2) / low | carried;
            }
        }
    }
}

/// The board at board_ptr: 0 value, 1 result, 2 child_value. For the page and table_check.mjs.
#[no_mangle]
pub extern "C" fn table_probe(kind: u32) -> i32 {
    let board = unsafe { crate::BOARD };
    match kind {
        0 => value(&board),
        1 => result(&board),
        _ => child_value(&board),
    }
}
