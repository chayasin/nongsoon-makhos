//! Win, draw or loss of every position with 6 pieces, in a file a browser can load (made by compact_make.rs).
//!
//! What is not stored, because it follows from the rest:
//! - A position with a capture. Captures are forced and lead to the table of 5 pieces.
//! - One side to move of nearly every ending. If the side with more pieces is to move, it is stored; with 3 against 3, if the side
//!   with fewer men is. The other way round one move leads to a stored position, also after a promotion.
//! - Distances. The search has to make progress by itself.
//!
//! The rest is cut into blocks of about a thousand places in the order of tablebase6.py. A block is one number of an arithmetic
//! coder, whose guesses come from the neighbours that are already known. A block of right guesses only takes no byte at all.
//! Blocks are unpacked when somebody asks, and the last ones used are kept.
use crate::table::{self, Pos};
use crate::{clock, Board, STEP};

/// BINOM[n][k]: ways to choose k of n squares
pub(crate) const BINOM: [[u32; 7]; 33] = {
    let mut t = [[0; 7]; 33];
    let mut n = 0;
    while n <= 32 {
        t[n][0] = 1;
        let mut k = 1;
        while k < 7 && n > 0 {
            t[n][k] = t[n - 1][k - 1] + t[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    t
};

// ---------------------------------------------------------------- order of the positions

/// How many squares of a set lie before square s
fn before(set: u32, s: u32) -> usize {
    (set & ((1u32 << s) - 1)).count_ones() as usize
}

/// Order of a set among all sets with as many squares; place: the number of a square
fn rank(mut set: u32, place: impl Fn(u32) -> usize) -> u32 {
    let (mut sum, mut i) = (0, 0);
    while set != 0 {
        i += 1;
        sum += BINOM[place(set.trailing_zeros())][i];
        set &= set - 1;
    }
    sum
}

/// The set of k numbers with this rank
fn unrank(mut rank: u32, k: usize) -> u32 {
    let (mut set, mut x) = (0, 32);
    for i in (1..=k).rev() {
        loop {
            x -= 1;
            if BINOM[x][i] <= rank {
                break;
            }
        }
        rank -= BINOM[x][i];
        set |= 1 << x;
    }
    set
}

/// The next larger number with as many bits
fn following(set: u32) -> u32 {
    if set == 0 {
        return 0;
    }
    let low = set & set.wrapping_neg();
    let carried = set as u64 + low as u64;
    ((((carried ^ set as u64) >> 2) / low as u64) | carried) as u32
}

/// An ending: my men, my kings, their men, their kings
#[derive(Clone, Copy)]
pub(crate) struct Class {
    pub kinds: [usize; 4],
    pub free: usize,       // squares without men
    pub their_ways: u32,   // ways to place their kings, for given men and kings of mine
    pub kings_ways: u32,   // ways to place all kings, for given men
    pub places: u32,       // in all; two men may share a square, such places are never used
    pub block: u32,        // places in a block
}

pub(crate) const BLOCK: u32 = 128;
const NONE: Class = Class { kinds: [0; 4], free: 0, their_ways: 0, kings_ways: 0, places: 0, block: 0 };

/// Whether positions of this ending are stored
pub(crate) const fn stored(a: usize, b: usize, c: usize, d: usize) -> bool {
    a + b > c + d || a + b == c + d && a <= c
}

pub(crate) const CLASSES: usize = 37;
/// Any ending, stored or not
pub(crate) const fn shape(a: usize, b: usize, c: usize, d: usize) -> Class {
    let free = 32 - a - c;
    let their_ways = BINOM[free - b][d];
    let kings_ways = BINOM[free][b] * their_ways;
    // whole placings of the men if they are small, else whole rows of their kings
    let unit = if kings_ways <= BLOCK { kings_ways } else if their_ways <= BLOCK { their_ways } else { 1 };
    Class { kinds: [a, b, c, d], free, their_ways, kings_ways, places: BINOM[28][a] * BINOM[28][c] * kings_ways, block: BLOCK / unit * unit }
}

const LIST: ([Class; CLASSES], [[[u8; 7]; 7]; 7]) = {
    let (mut list, mut numbers, mut n) = ([NONE; CLASSES], [[[255; 7]; 7]; 7], 0);
    let mut code = 0;
    while code < 343 {
        let (a, b, c) = (code / 49, code / 7 % 7, code % 7);
        if a + b + c <= 6 && a + b > 0 && a + b < 6 {
            let d = 6 - a - b - c;
            if stored(a, b, c, d) {
                list[n] = shape(a, b, c, d);
                numbers[a][b][c] = n as u8;
                n += 1;
            }
        }
        code += 1;
    }
    assert!(n == CLASSES);
    (list, numbers)
};
pub(crate) const LISTED: [Class; CLASSES] = LIST.0;
static CLASS: [Class; CLASSES] = LISTED;
static NUMBER: [[[u8; 7]; 7]; 7] = LIST.1;

impl Class {
    /// Place of a position of this ending
    fn place(&self, p: Pos) -> u32 {
        let [_, b, c, d] = self.kinds;
        let (men, kings, their_men, their_kings) = (p.me & !p.kings, p.me & p.kings, p.opp & !p.kings, p.opp & p.kings);
        let free = !(men | their_men);
        let i = rank(men, |s| s as usize - 4) * BINOM[28][c] + rank(their_men, |s| s as usize);
        let i = i * BINOM[self.free][b] + rank(kings, |s| before(free, s));
        i * BINOM[self.free - b][d] + rank(their_kings, |s| before(free & !kings, s))
    }

    /// Every position from place `from` on, `count` places, in order: (distance from `from`, position). Impossible ones are left out
    pub(crate) fn walk(&self, from: u32, count: u32, mut visit: impl FnMut(usize, Pos)) {
        let [a, b, c, d] = self.kinds;
        let mut at = from;
        let end = (from + count).min(self.places);
        let number = from / self.kings_ways;
        let (mut my_set, mut their_set) = (unrank(number / BINOM[28][c], a), unrank(number % BINOM[28][c], c));
        while at < end {
            let (number, mut inside) = (at / self.kings_ways, at % self.kings_ways);
            let next = (at - inside + self.kings_ways).min(end);
            let (men, theirs) = (my_set << 4, their_set);
            if (number + 1) % BINOM[28][c] == 0 {
                (my_set, their_set) = (following(my_set), (1 << c) - 1);
            } else {
                their_set = following(their_set);
            }
            if men & theirs != 0 {
                at = next;
                continue;
            }
            if self.kings_ways == 1 {
                visit((at - from) as usize, Pos { me: men, opp: theirs, kings: 0 });
                at = next;
                continue;
            }
            let squares = |mut free: u32| {
                let (mut t, mut n) = ([0u8; 32], 0);
                while free != 0 {
                    t[n] = free.trailing_zeros() as u8;
                    n += 1;
                    free &= free - 1;
                }
                t
            };
            let spread = |mut set: u32, on: &[u8; 32]| {
                let mut x = 0u32;
                while set != 0 {
                    x |= 1 << on[set.trailing_zeros() as usize];
                    set &= set - 1;
                }
                x
            };
            let free = squares(!(men | theirs));
            let mut mine = unrank(inside / self.their_ways, b);
            let mut yours = unrank(inside % self.their_ways, d);
            while at < next {
                let kings = spread(mine, &free);
                let left = squares(!(men | theirs | kings));
                let row = (self.their_ways - inside % self.their_ways).min(next - at);
                for _ in 0..row {
                    let their_kings = spread(yours, &left);
                    visit((at - from) as usize, Pos { me: men | kings, opp: theirs | their_kings, kings: kings | their_kings });
                    yours = following(yours);
                    at += 1;
                }
                inside += row;
                mine = following(mine);
                yours = (1 << d) - 1;
            }
        }
    }
}

// ---------------------------------------------------------------- guesses

/// What is known of the places of a block: 0 loss, 1 draw, 2 win, 3 nothing, 4 a capture
pub(crate) type Known = [u8; BLOCK as usize];
/// Sizes of the tables of weights. Each guess adds one weight of every table
pub(crate) const K: usize = 7;
pub(crate) const TABLES: [usize; K] = [1 << 14, 1 << 12, 1 << 12, 1 << 12, 1 << 12, 1 << 12, 1 << 12];
pub(crate) const WEIGHTS: usize = TABLES[0] + TABLES[1] + TABLES[2] + TABLES[3] + TABLES[4] + TABLES[5] + TABLES[6];
pub(crate) type Signs = [u16; K];

/// What the places with the same men have in common
pub(crate) struct Men {
    men: u32,
    their_men: u32,
    first: i64,         // first place with these men, counted from the start of the block
    number: [u8; 32],   // of each square among the free ones
    ahead: usize,
    low: usize,         // my man nearest to its goal, and theirs
    high: usize,
}

impl Men {
    pub(crate) fn none() -> Men {
        Men { men: 0, their_men: 0, first: i64::MIN, number: [0; 32], ahead: 0, low: 0, high: 0 }
    }

    fn set(&mut self, class: &Class, from: u32, p: Pos) {
        let (men, theirs) = (p.me & !p.kings, p.opp & !p.kings);
        if self.first != i64::MIN && men == self.men && theirs == self.their_men {
            return;
        }
        let place = class.place(p);
        let first = (place - place % class.kings_ways) as i64 - from as i64;
        *self = Men { men, their_men: theirs, first, ..Men::none() };
        if p.kings != 0 {
            let mut n = 0;
            for s in 0..32 {
                self.number[s] = n;
                n += (!(men | theirs) >> s & 1) as u8;
            }
        }
        // steps the men of both sides have to go
        let mut tempo = 0;
        for r in 0..8 {
            tempo += r * ((men >> (4 * r) & 15).count_ones() as i32) - (7 - r) * (theirs >> (4 * r) & 15).count_ones() as i32;
        }
        self.ahead = (tempo + 8).clamp(0, 15) as usize;
        (self.low, self.high) = (low(men), high(theirs));
    }

    /// Place in the block of these men with these kings; negative if it lies before the block
    fn place(&self, class: &Class, mut kings: u32, their_kings: u32) -> i64 {
        let (mine, mut left) = (kings, their_kings);
        let (mut a, mut b, mut i) = (0, 0, 0);
        while kings != 0 {
            i += 1;
            a += BINOM[self.number[kings.trailing_zeros() as usize & 31] as usize & 31][i];
            kings &= kings - 1;
        }
        i = 0;
        while left != 0 {
            let s = left.trailing_zeros();
            i += 1;
            b += BINOM[(self.number[s as usize & 31] as usize - before(mine, s)) & 31][i];
            left &= left - 1;
        }
        self.first + (a * class.their_ways + b) as i64
    }
}

fn low(set: u32) -> usize {
    set.trailing_zeros() as usize & 31
}
fn high(set: u32) -> usize {
    (31 - (set | 1).leading_zeros()) as usize
}

/// What the guess at a position depends on: its place in each table
pub(crate) fn signs(class: &Class, from: u32, p: Pos, known: &Known, last: u8, same: &mut Men) -> Signs {
    same.set(class, from, p);
    let occupied = p.me | p.opp;
    let (kings, their_kings) = (p.me & p.kings, p.opp & p.kings);
    let mut count = [0usize; 5];
    let mut near = [0usize; 3]; // by the piece that moves: my king, their king, a man
    // the same position with one piece a step nearer to square 0: it lies before this one
    let mut left = p.kings;
    while left != 0 {
        let s = left.trailing_zeros() as usize;
        left &= left - 1;
        let mine = p.me >> s & 1;
        for d in 0..2 {
            let t = STEP[s][d];
            if t < 0 || occupied >> t & 1 != 0 {
                continue;
            }
            let change = 1 << s | 1 << t;
            let place = same.place(class, kings ^ change * mine, their_kings ^ change * (1 - mine));
            if place >= 0 {
                let k = known[place as usize & 255] as usize;
                count[k] += 1;
                if k < 3 {
                    near[1 - mine as usize] |= 1 << k;
                }
            }
        }
    }
    let mut left = if class.block > class.kings_ways { occupied & !p.kings } else { 0 };
    while left != 0 {
        let s = left.trailing_zeros() as usize;
        left &= left - 1;
        let mine = p.me >> s & 1;
        for d in 0..2 {
            let t = STEP[s][d];
            if t < 0 || occupied >> t & 1 != 0 || (mine == 1 && t < 4) {
                continue;
            }
            let change = 1 << s | 1 << t;
            let place = class.place(Pos { me: p.me ^ change * mine, opp: p.opp ^ change * (1 - mine), kings: p.kings });
            if place >= from {
                let k = known[(place - from) as usize & 255] as usize;
                count[k] += 1;
                if k < 3 {
                    near[2] |= 1 << k;
                }
            }
        }
    }
    let some = |n: usize| n.min(3);
    let around = some(count[0]) * 16 + some(count[1]) * 4 + some(count[2]);
    let mut most = if count[0] > 0 { 0 } else { 3 };
    for k in 1..3 {
        if count[k] > 0 && (most == 3 || count[k] >= count[most]) {
            most = k;
        }
    }
    // the squares of the kings; a side without kings shows a man instead
    let mine = if kings != 0 { low(kings) } else { same.low };
    let yours = if their_kings != 0 { low(their_kings) } else { same.high };
    let (x, y) = if kings.count_ones() > 1 { (high(kings), low(kings)) } else if their_kings.count_ones() > 1 { (high(their_kings), low(their_kings)) } else { (same.low, same.high) };
    [
        (((around * 16 + same.ahead) * 4 + last as usize) * 4 + some(count[4])) as u16,
        ((mine * 32 + yours) * 4 + most) as u16,
        ((x * 32 + y) * 4 + last as usize) as u16,
        (((near[0] * 8 + near[1]) * 8 + near[2]) * 8 + same.low / 4) as u16,
        ((same.low * 32 + same.high) * 4 + last as usize) as u16,
        ((mine * 32 + same.high) * 4 + most) as u16,
        ((yours * 32 + same.low) * 4 + most) as u16,
    ]
}

/// SURE[x]: chance of a yes, times 65536, for a sum of weights x/16 (natural logarithm of the odds), only for sums above 0
pub(crate) const STEPS: usize = 192;
pub(crate) const SURE: [u32; STEPS] = {
    // e^(1/16) by its series is exact enough, and constant expressions are the same on every machine
    let (mut t, mut odds, mut i) = ([0; STEPS], 1.0f64, 0);
    while i < STEPS {
        let p = odds / (1.0 + odds) * 65536.0;
        t[i] = if p > 65535.0 { 65535 } else { p as u32 };
        odds *= 1.0644944589178593;
        i += 1;
    }
    t
};

/// The guess for a sum of weights: (the likelier answer, its chance)
pub(crate) fn guess(sum: i32) -> (bool, u32) {
    (sum >= 0, SURE[(sum.unsigned_abs() as usize).min(STEPS - 1)])
}

/// Weights of one ending, for two questions: won? if not, drawn?
pub(crate) struct Model {
    pub first: u32, // number of its first block
    pub base: [i16; 2],
    pub weights: Vec<[i8; 2]>, // empty if the ending is always the same
}

impl Model {
    pub(crate) fn sum(&self, s: &Signs, question: usize) -> i32 {
        let (mut at, mut sum) = (0, self.base[question] as i32);
        for k in 0..K {
            sum += self.weights[at + s[k] as usize][question] as i32;
            at += TABLES[k];
        }
        sum
    }
}

// ---------------------------------------------------------------- arithmetic coder

/// Reads the number of a block; behind its last byte come zeros
pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    range: u32,
    code: u32,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Reader<'a> {
        let mut r = Reader { bytes, at: 0, range: u32::MAX, code: 0 };
        for _ in 0..4 {
            r.shift();
        }
        r
    }

    fn shift(&mut self) {
        self.code = self.code << 8 | self.bytes.get(self.at).copied().unwrap_or(0) as u32;
        self.at += 1;
    }

    /// The answer, given the likelier one and its chance times 65536
    pub(crate) fn read(&mut self, (likely, chance): (bool, u32)) -> bool {
        let bound = (self.range >> 16) * chance;
        let right = self.code < bound;
        if right {
            self.range = bound;
        } else {
            self.code -= bound;
            self.range -= bound;
        }
        while self.range < 1 << 24 {
            self.range <<= 8;
            self.shift();
        }
        likely == right
    }
}

/// Learns a chance while reading or writing the weights and the lengths of the blocks
pub(crate) struct Learner(pub Vec<u16>);

impl Learner {
    pub(crate) fn new(n: usize) -> Learner {
        Learner(vec![1 << 15; n])
    }
    pub(crate) fn guess(&self, i: usize) -> (bool, u32) {
        let yes = self.0[i] as u32;
        if yes >= 1 << 15 { (true, yes) } else { (false, 65536 - yes) }
    }
    pub(crate) fn learn(&mut self, i: usize, yes: bool) {
        let c = &mut self.0[i];
        if yes { *c += (65535 - *c) >> 5 } else { *c -= *c >> 5 }
        *c = (*c).clamp(64, 65535 - 64);
    }
}

/// Both directions of the head of the file go through this: `bit` reads a bit, or writes the one it is given
pub(crate) trait Bits {
    fn bit(&mut self, guess: (bool, u32), bit: bool) -> bool;
}
impl Bits for Reader<'_> {
    fn bit(&mut self, guess: (bool, u32), _: bool) -> bool {
        self.read(guess)
    }
}

/// A number below 2^16 in the company of `kind` (below 20): how many bits it has, then the bits. Returns the number and that length
pub(crate) fn number(b: &mut impl Bits, l: &mut Learner, kind: usize, x: u32) -> (u32, usize) {
    let bits = 32 - x.leading_zeros();
    let mut node = 1;
    for i in (0..5).rev() {
        let slot = kind * 1024 + node;
        let bit = b.bit(l.guess(slot), bits >> i & 1 != 0);
        l.learn(slot, bit);
        node = node * 2 + bit as usize;
    }
    let bits = node - 32;
    let mut y = if bits == 0 { 0 } else { 1u32 };
    for i in (0..bits.saturating_sub(1)).rev() {
        // the first bits after the leading one are worth learning
        let slot = kind * 1024 + 32 + bits * 32 + if y < 16 { y as usize } else { 16 + i.min(15) };
        let bit = b.bit(l.guess(slot), x >> i & 1 != 0);
        l.learn(slot, bit);
        y = y << 1 | bit as u32;
    }
    (y, bits)
}
pub(crate) const KINDS: usize = 20;

// ---------------------------------------------------------------- the file

pub(crate) const MAGIC: &[u8; 8] = b"MAKHOS6C";
pub(crate) const HEAD: usize = 32; // magic, number of blocks, bytes of weights and lengths, bytes of blocks, 0, checksum

/// Eight bytes at a time; any change of the file changes it, short of bad luck of 1 in 2^64
pub(crate) fn checksum(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ bytes.len() as u64;
    for part in bytes.chunks(8) {
        let mut x = [0; 8];
        x[..part.len()].copy_from_slice(part);
        h = (h ^ u64::from_le_bytes(x)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 29;
    }
    h
}

const NEAR: usize = 16; // blocks between two known starts
const SLOTS: usize = 1 << 16; // blocks kept unpacked
const OLD: u32 = if cfg!(target_arch = "wasm32") { 10 } else { 20 }; // 42 MB, or 40 KB in the browser

/// A search has to be repeatable after `forget`, and it may see what is unpacked already. So what was unpacked before that counts as
/// packed, but whoever asks to unpack it gets it without the work
#[derive(Clone, Copy)]
struct Kept {
    block: u32,
    count: u8, // how many of its places the search may see
    had: u8,   // and how many there are
    age: u16,  // AGE when it was asked for; an older one is forgotten
    results: [u8; BLOCK as usize / 4],
}

struct Compact {
    file: Vec<u8>,
    models: Vec<Model>,
    lengths: Vec<u8>,
    starts: Vec<u32>,
    kept: Vec<Kept>,
    old: Vec<Kept>, // more of them, only for unpacking faster
    ready: bool,
}

impl Compact {
    const fn none() -> Compact {
        Compact { file: Vec::new(), models: Vec::new(), lengths: Vec::new(), starts: Vec::new(), kept: Vec::new(), old: Vec::new(), ready: false }
    }

    fn bytes(&self, block: u32) -> &[u8] {
        let (block, near) = (block as usize, block as usize / NEAR);
        let start = self.starts[near] as usize + self.lengths[near * NEAR..block].iter().map(|x| *x as usize).sum::<usize>();
        &self.file[start..start + self.lengths[block] as usize]
    }
}

static mut C: Compact = Compact::none();
static mut AGE: u16 = 1;
const NOBODY: Kept = Kept { block: u32::MAX, count: 0, had: 0, age: 0, results: [0; BLOCK as usize / 4] };

pub(crate) fn read_models(b: &mut impl Bits, models: &mut Vec<Model>) {
    let mut l = Learner::new(KINDS * 1024);
    let writing = !models.is_empty();
    for k in 0..CLASSES {
        if !writing {
            models.push(Model { first: 0, base: [0; 2], weights: Vec::new() });
        }
        let m = &mut models[k];
        let some = number(b, &mut l, 0, !m.weights.is_empty() as u32).0 != 0;
        for x in &mut m.base {
            *x = (number(b, &mut l, 1, (*x as i32 + 1024) as u32).0 as i32 - 1024) as i16;
        }
        if some && !writing {
            m.weights = vec![[0; 2]; WEIGHTS];
        }
        let mut before = [0; 2];
        for w in &mut m.weights {
            for q in 0..2 {
                // small numbers of both signs: 0, -1, 1, -2, 2 ...
                let x = w[q] as i32;
                let (y, bits) = number(b, &mut l, 2 + q * 9 + before[q], ((x << 1) ^ (x >> 31)) as u32);
                w[q] = ((y >> 1) as i32 ^ -((y & 1) as i32)) as i8;
                before[q] = bits.min(8);
            }
        }
    }
}

pub(crate) fn read_lengths(b: &mut impl Bits, lengths: &mut [u8]) {
    let mut l = Learner::new(KINDS * 1024);
    let mut before = 0;
    for x in lengths {
        let (y, bits) = number(b, &mut l, before, *x as u32);
        *x = y as u8;
        before = bits.min(KINDS - 1);
    }
}

/// Room for a file of this length, 0 if it cannot be one
#[no_mangle]
pub extern "C" fn compact_alloc(bytes: usize) -> *mut u8 {
    let c = unsafe { &mut C };
    c.ready = false;
    c.file = Vec::new();
    if !(HEAD..64 << 20).contains(&bytes) || c.file.try_reserve_exact(bytes).is_err() {
        return core::ptr::null_mut();
    }
    c.file.resize(bytes, 0);
    c.file.as_mut_ptr()
}

/// After the file was written there: nonzero if it is sound and in use
#[no_mangle]
pub extern "C" fn compact_finish() -> u32 {
    let c = unsafe { &mut C };
    c.ready = false;
    let sound = open(c);
    if !sound {
        *c = Compact::none();
    }
    c.ready = sound;
    sound as u32
}

/// The same for the native engine
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn load(file: &[u8]) -> std::io::Result<()> {
    let to = compact_alloc(file.len());
    if !to.is_null() {
        unsafe { core::ptr::copy_nonoverlapping(file.as_ptr(), to, file.len()) }
    }
    if to.is_null() || compact_finish() == 0 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "the compact table is damaged"));
    }
    Ok(())
}

fn open(c: &mut Compact) -> bool {
    let f = &c.file;
    if f.len() < HEAD || &f[..8] != MAGIC {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([f[i], f[i + 1], f[i + 2], f[i + 3]]) as usize;
    let (blocks, head, body) = (word(8), word(12), word(16));
    if HEAD.checked_add(head).and_then(|x| x.checked_add(body)) != Some(f.len()) {
        return false;
    }
    if checksum(&f[HEAD..]).to_le_bytes() != f[24..32] {
        return false;
    }
    let mut b = Reader::new(&f[HEAD..HEAD + head]);
    c.models = Vec::new();
    read_models(&mut b, &mut c.models);
    let mut n = 0;
    for (class, m) in LISTED.iter().zip(&mut c.models) {
        m.first = n;
        if !m.weights.is_empty() {
            n += class.places.div_ceil(class.block);
        }
    }
    if n as usize != blocks {
        return false;
    }
    c.lengths = vec![0; blocks];
    read_lengths(&mut b, &mut c.lengths);
    c.starts = Vec::with_capacity(blocks / NEAR + 1);
    let mut at = HEAD + head;
    for part in c.lengths.chunks(NEAR) {
        c.starts.push(at as u32);
        at += part.iter().map(|x| *x as usize).sum::<usize>();
    }
    if at != f.len() {
        return false;
    }
    c.kept = vec![NOBODY; SLOTS];
    c.old = vec![NOBODY; 1 << OLD];
    true
}

// ---------------------------------------------------------------- in the search

/// Scores of a won ending that the search reaches by a capture, and of one it is in and has to win. The second kind lies
/// below every win that is counted out, and the network says which positions are nearer to it
const REACHED: i32 = 3000;
const WON: i32 = 10000;
const HINT: i32 = 900;
const UNPACK_FROM: i32 = 2; // depth

static mut ALLOWED: bool = true;
static mut USED: bool = true; // whoever plays now may use it at all
static mut ROOT: i32 = 0; // 1 or -1: the root has 6 pieces and is won or lost

pub(crate) enum Judged {
    Score(i32),
    Won(i32),
    Unknown,
}

/// The last plies only ask for what is unpacked already, so a search that has to be repeatable starts without any
pub(crate) fn forget() {
    unsafe {
        AGE = AGE.wrapping_add(1);
        if AGE == 0 {
            C.kept.fill(NOBODY);
            AGE = 1;
        }
    }
}

/// Off for Trickster. What the searches left does not fit the other way of scoring
pub(crate) fn allow(yes: bool) {
    unsafe {
        let yes = yes && USED;
        if ALLOWED != yes && C.ready {
            crate::reset();
        }
        ALLOWED = yes;
    }
}

/// 0: every search from now on, also `search` and `analyse`, is as if there was no such file. The web app has one engine for
/// all characters, and only Master may know these endings
#[no_mangle]
pub extern "C" fn compact_use(yes: u32) {
    unsafe { USED = yes != 0 }
    allow(true);
}

pub(crate) fn in_use() -> bool {
    unsafe { C.ready && ALLOWED && table::ready() }
}

/// Before a search from `board`
pub(crate) fn begin(board: &Board) {
    let p = Pos::new(board);
    unsafe { ROOT = if in_use() && p.pieces() == 6 && p.legal() { result(p) } else { 0 } }
}

pub(crate) fn judge(board: &Board, ply: i32, depth: i32) -> Judged {
    let p = Pos::new(board);
    if !p.legal() {
        return Judged::Unknown;
    }
    // To unpack a block takes as long as several positions of a search: not for the last ones. But once the root is won or
    // lost, all scores have to be of the same kind
    let Some(won) = result_if(p, depth >= UNPACK_FROM || unsafe { ROOT } != 0) else {
        return Judged::Unknown;
    };
    // On the way from a won root without a mistake so far: go on, there is no distance to rely on
    let expected = unsafe { if ply % 2 == 0 { ROOT } else { -ROOT } };
    if won == 0 || won != expected {
        return Judged::Score(won * (REACHED - ply));
    }
    if clock::at(p, ply) >= clock::PLIES { Judged::Score(0) } else { Judged::Won(won) }
}

/// What the network says, or how near an ending known to be won (1) or lost (-1) seems to its end
pub(crate) fn won_score(won: i32, judged: i32) -> i32 {
    if won == 0 { judged } else { won * WON + judged.clamp(-HINT, HINT) }
}

/// Result of the position on BOARD, for tests: 1, 0, -1, or 127 if it is not covered
#[no_mangle]
pub extern "C" fn compact_probe() -> i32 {
    let board = unsafe { &crate::BOARD };
    if covers(board) { result(Pos::new(board)) } else { table::INVALID }
}

pub(crate) fn covers(board: &Board) -> bool {
    let p = Pos::new(board);
    unsafe { C.ready && table::ready() && p.pieces() == 6 && p.legal() }
}

/// The first `count` results of a block, as in Known
pub(crate) fn unpack(class: &Class, model: &Model, number: u32, count: u32, bytes: &[u8]) -> Known {
    let mut known = [3; BLOCK as usize];
    let (mut r, mut last, mut men) = (Reader::new(bytes), 3, Men::none());
    let from = number * class.block;
    class.walk(from, count.min(class.block), |at, p| {
        known[at] = if p.can_capture() {
            4
        } else {
            let s = signs(class, from, p, &known, last, &mut men);
            last = if r.read(guess(model.sum(&s, 0))) { 2 } else { r.read(guess(model.sum(&s, 1))) as u8 };
            last
        };
    });
    known
}

/// For the check: how many positions of a stored block there are, and how many are not `right(result, place)`
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn block(a: usize, b: usize, c: usize, number: u32, right: &impl Fn(i32, u32) -> bool) -> (u64, u64) {
    let k = NUMBER[a][b][c] as usize;
    let (class, m, all) = (&CLASS[k], unsafe { &C.models[k] }, unsafe { &C });
    let (from, always) = (number * class.block, if m.base[0] >= 0 { 2 } else { 0 });
    let known = if m.weights.is_empty() { [always; BLOCK as usize] } else { unpack(class, m, number, class.block, all.bytes(m.first + number)) };
    let (mut n, mut bad) = (0, 0);
    class.walk(from, class.block, |at, p| {
        n += 1;
        let r = if p.can_capture() { table::after_captures(p) } else { known[at] as i32 - 1 };
        bad += !right(r, from + at as u32) as u64;
    });
    (n, bad)
}

/// Where the result of a stored position without a capture is found
enum Stored {
    Known(i32), // 1, 0 or -1
    Packed(Spot),
}

#[derive(Clone, Copy)]
struct Spot {
    class: usize,
    number: u32, // of the block in its ending
    at: u32,     // place in the block
    block: u32,  // number of the block in the file, or ALWAYS + 1 + the result if all are the same
    slot: usize,
}
const ALWAYS: u32 = u32::MAX - 8;

/// The first half: where to look. The processor may bring that part of the memory while other positions are being located
fn locate(c: &Compact, p: Pos) -> Spot {
    let (men, kings, their_men) = (p.me & !p.kings, p.me & p.kings, p.opp & !p.kings);
    let k = NUMBER[men.count_ones() as usize][kings.count_ones() as usize][their_men.count_ones() as usize] as usize;
    let (class, model) = (&CLASS[k], &c.models[k]);
    if model.weights.is_empty() {
        return Spot { class: k, number: 0, at: 0, block: if model.base[0] >= 0 { ALWAYS + 2 } else { ALWAYS }, slot: 0 }; // always the same
    }
    let place = class.place(p);
    let (number, at) = (place / class.block, place % class.block);
    let block = model.first + number;
    let slot = block.wrapping_mul(0x9e37_79b1) as usize >> 16;
    let kept = &c.kept[slot];
    crate::fetch(kept as *const Kept as *const u8);
    crate::fetch(&kept.results[at as usize / 4]);
    Spot { class: k, number, at, block, slot }
}

/// The second half: look
fn known(c: &Compact, spot: Spot) -> Stored {
    let Spot { at, block, slot, .. } = spot;
    if block >= ALWAYS {
        return Stored::Known((block - ALWAYS) as i32 - 1);
    }
    let kept = &c.kept[slot];
    if kept.block == block && at < kept.count as u32 && kept.age == unsafe { AGE } {
        return Stored::Known((kept.results[at as usize / 4] >> (2 * (at % 4)) & 3) as i32 - 1);
    }
    Stored::Packed(spot)
}

fn fetch(c: &mut Compact, found: Stored) -> i32 {
    let Spot { class: k, number, at, block, slot } = match found {
        Stored::Known(r) => return r,
        Stored::Packed(spot) => spot,
    };
    // No further than to the place that is asked for: the rest may never be needed
    let count = (at / 16 + 1) * 16;
    let age = unsafe { AGE };
    let kept = &mut c.kept[slot];
    if kept.block == block && kept.had as u32 >= count {
        (kept.count, kept.age) = (count as u8, age);
        return (kept.results[at as usize / 4] >> (2 * (at % 4)) & 3) as i32 - 1;
    }
    let old = &mut c.old[block.wrapping_mul(0x9e37_79b1) as usize >> (32 - OLD)];
    if old.block == block && old.had as u32 >= count {
        c.kept[slot] = Kept { count: count as u8, age, ..*old };
        return (old.results[at as usize / 4] >> (2 * (at % 4)) & 3) as i32 - 1;
    }
    let known = unpack(&CLASS[k], &c.models[k], number, count, c.bytes(block));
    let kept = &mut c.kept[slot];
    (kept.block, kept.count, kept.had, kept.age) = (block, count as u8, count as u8, age);
    for (four, x) in known.chunks(4).zip(&mut kept.results) {
        *x = four.iter().rev().fold(0, |x, k| x << 2 | k & 3);
    }
    c.old[block.wrapping_mul(0x9e37_79b1) as usize >> (32 - OLD)] = *kept;
    known[at as usize] as i32 - 1
}

/// Who wins a legal position with 6 pieces: 1, 0 or -1. Needs the table of 5 pieces as well
pub(crate) fn result(p: Pos) -> i32 {
    result_if(p, true).unwrap_or(0)
}

/// The same, but unpack: false gives up (None) when a block would have to be unpacked
fn result_if(p: Pos, unpack: bool) -> Option<i32> {
    if p.can_capture() {
        return Some(table::after_captures(p));
    }
    let c = unsafe { &mut C };
    let count = |set: u32| set.count_ones() as usize;
    if stored(count(p.me & !p.kings), count(p.me & p.kings), count(p.opp & !p.kings), count(p.opp & p.kings)) {
        let found = known(c, locate(c, p));
        return (unpack || matches!(found, Stored::Known(_))).then(|| fetch(c, found));
    }
    // One move leads to stored positions
    let occupied = p.me | p.opp;
    let (mut best, mut left) = (-1, p.me);
    // Three rounds, so that the slow memory is asked for all moves at once: where to look; what is unpacked; what follows a capture
    let mut spots = [const { core::mem::MaybeUninit::<Spot>::uninit() }; 64];
    let mut captures = [const { core::mem::MaybeUninit::<Pos>::uninit() }; 64];
    let (mut n, mut m) = (0, 0);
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
                    captures[m].write(child);
                    m += 1;
                } else {
                    spots[n].write(locate(c, child));
                    n += 1;
                }
                if king == 0 {
                    break;
                }
                to = STEP[to as usize][d];
            }
        }
    }
    // Those that are unpacked already; the others stay in front, in their order
    let spots = unsafe { core::slice::from_raw_parts_mut(spots.as_mut_ptr() as *mut Spot, n) };
    let captures = unsafe { core::slice::from_raw_parts(captures.as_ptr() as *const Pos, m) };
    let mut later = 0;
    for i in 0..n {
        match known(c, spots[i]) {
            Stored::Known(r) => best = best.max(-r),
            Stored::Packed(spot) => {
                spots[later] = spot;
                later += 1;
            }
        }
    }
    if best == 1 || captures.iter().any(|child| {
        best = best.max(-table::after_captures(*child));
        best == 1
    }) {
        return Some(1);
    }
    if later > 0 && !unpack {
        return None;
    }
    for spot in &spots[..later] {
        let found = known(c, *spot); // another move may have unpacked it
        best = best.max(-fetch(c, found));
        if best == 1 {
            break;
        }
    }
    Some(best)
}
