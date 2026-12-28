//! The evaluation: a table of squares and a network in integer maths, as `evaluate` in makhos/engine/alphabeta.py.
//! The network may be 512 or 1024 wide, with 1, 4 or 8 experts; the length of its file tells which.
//!
//! Three things make it fast, and none changes a score:
//! - The first layer is not summed anew. The sums of an earlier position are kept for every depth of the search, and only
//!   the squares that differ are added or taken away. Any kept position will do, so nothing can go stale.
//! - About half of the neurons are 0 after clamping. The second layer goes through the neurons in twos and leaves out a two of zeros.
//! - The search meets about a quarter of its positions again; their scores are remembered.

use crate::table::Pos;
use crate::{Board, MAX_PLY};
use kernel::{forward, update};
#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
use packed as kernel;
#[cfg(not(any(target_arch = "wasm32", target_arch = "x86_64")))]
use plain as kernel;

const WIDEST: usize = 1024;
const MOST_EXPERTS: usize = 8;

/// Bytes of the file up to the layers of further experts: w1, b1, the first layer, the table, the numbers for hashing
const fn net_size(width: usize) -> usize {
    129 * width * 2 + layer_size(width) + 128 * 4 + 160 * 8
}
/// Bytes of one expert: w2, b2, w3
const fn layer_size(width: usize) -> usize {
    16 * width * 2 + 32 * 4
}
const ROOM: usize = net_size(WIDEST) + (MOST_EXPERTS - 1) * layer_size(WIDEST);

#[cfg_attr(target_arch = "wasm32", repr(C, align(16)))]
#[cfg_attr(not(target_arch = "wasm32"), repr(C, align(64)))]
struct File([u8; ROOM]);

/// The small output network. There may be several, the experts: one for each phase of the game.
#[derive(Clone, Copy)]
#[cfg_attr(target_arch = "wasm32", repr(C, align(16)))]
#[cfg_attr(not(target_arch = "wasm32"), repr(C, align(64)))]
struct Layer {
    w2: [[[i16; 2]; 16]; WIDEST / 2], // times 1024; turned round against the file: [two neurons][output][which of the two]
    b2: [i32; 16],                    // times 2^20
    w3: [i32; 16],                    // times 2^12
}

/// The sums of a position: the first layer before clamping, and the table of squares
#[derive(Clone, Copy)]
#[cfg_attr(target_arch = "wasm32", repr(C, align(16)))]
#[cfg_attr(not(target_arch = "wasm32"), repr(C, align(64)))]
struct Sums {
    first: [i16; WIDEST],
    board: Board,
    full: i32,
    empty: i32,
}

static mut FILE: File = File([0; ROOM]); // written by fast.py or export_net.py, little endian like WebAssembly
static mut WIDTH: usize = 512;
static mut EXPERTS: usize = 1;
static mut LAYERS: [Layer; MOST_EXPERTS] = unsafe { core::mem::zeroed() };
static mut TABLE: [[[i32; 32]; 2]; 2] = [[[0; 32]; 2]; 2]; // [full or empty board][man or king][square], times 2^12
static mut ZOBRIST: [[i64; 5]; 32] = [[0; 5]; 32];
static mut KEPT: [Sums; MAX_PLY + 1] = unsafe { core::mem::zeroed() }; // the last one is for positions outside the search

static mut SEEN: [(i64, i32); 1 << 14] = [(0, 0); 1 << 14]; // key and score of quiet positions with a move

/// The nonzero twos of the first layer
#[cfg_attr(target_arch = "wasm32", repr(C, align(16)))]
#[cfg_attr(not(target_arch = "wasm32"), repr(C, align(64)))]
struct Active {
    values: [i16; WIDEST],
    twos: [u16; WIDEST + 8],
    n: usize,
}
static mut ACTIVE: Active = unsafe { core::mem::zeroed() };

/// The rows of w1 that change
struct Rows {
    add: [*const i16; 32],
    take: [*const i16; 32],
    adds: usize,
    takes: usize,
}

/// PLACES[mask]: the places of its bits
#[cfg(any(target_feature = "simd128", target_arch = "x86_64"))]
static PLACES: [[u16; 8]; 256] = {
    let mut t = [[0; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let (mut n, mut bit) = (0, 0);
        while bit < 8 {
            if mask >> bit & 1 == 1 {
                t[mask][n] = bit as u16;
                n += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    t
};

#[cfg(target_feature = "simd128")]
mod kernel {
    use super::{Active, Layer, Rows, PLACES};
    use core::arch::wasm32::*;

    /// to = from + rows, and its clamped values in `active`
    pub unsafe fn update<const W: usize>(from: *const i16, to: *mut i16, rows: &Rows, active: &mut Active) {
        let (zero, one) = (i16x8_splat(0), i16x8_splat(1024));
        let (values, twos) = (active.values.as_mut_ptr(), active.twos.as_mut_ptr());
        let mut n = 0;
        for block in 0..W / 32 {
            let at = block * 32;
            let load = |p: *const i16, i: usize| v128_load(p.add(at + 8 * i) as *const v128);
            let mut a = [load(from, 0), load(from, 1), load(from, 2), load(from, 3)];
            for r in &rows.add[..rows.adds] {
                a = [i16x8_add(a[0], load(*r, 0)), i16x8_add(a[1], load(*r, 1)), i16x8_add(a[2], load(*r, 2)), i16x8_add(a[3], load(*r, 3))];
            }
            for r in &rows.take[..rows.takes] {
                a = [i16x8_sub(a[0], load(*r, 0)), i16x8_sub(a[1], load(*r, 1)), i16x8_sub(a[2], load(*r, 2)), i16x8_sub(a[3], load(*r, 3))];
            }
            for i in 0..4 {
                v128_store(to.add(at + 8 * i) as *mut v128, a[i]);
                a[i] = i16x8_min(i16x8_max(a[i], zero), one);
                v128_store(values.add(at + 8 * i) as *mut v128, a[i]);
            }
            for i in 0..2 {
                let some = i16x8_narrow_i32x4(i32x4_ne(a[2 * i], zero), i32x4_ne(a[2 * i + 1], zero));
                let mask = i16x8_bitmask(some);
                let places = v128_load(PLACES[mask as usize].as_ptr() as *const v128);
                v128_store(twos.add(n) as *mut v128, i16x8_add(places, i16x8_splat((at / 2 + 8 * i) as i16)));
                n += mask.count_ones() as usize;
            }
        }
        active.n = n;
    }

    /// The sum of the outputs above 0, times w3
    pub unsafe fn forward(active: &Active, layer: &Layer) -> i64 {
        let b2 = layer.b2.as_ptr() as *const v128;
        let mut t = [v128_load(b2), v128_load(b2.add(1)), v128_load(b2.add(2)), v128_load(b2.add(3))];
        for i in 0..active.n {
            let two = *active.twos.get_unchecked(i) as usize;
            let a = v128_load32_splat((active.values.as_ptr() as *const u32).add(two));
            let w = layer.w2.as_ptr().add(two) as *const v128;
            for k in 0..4 {
                t[k] = i32x4_add(t[k], i32x4_dot_i16x8(a, v128_load(w.add(k))));
            }
        }
        let mut sum = i64x2_splat(0);
        for k in 0..4 {
            let (x, w) = (i32x4_max(t[k], i32x4_splat(0)), v128_load((layer.w3.as_ptr() as *const v128).add(k)));
            sum = i64x2_add(sum, i64x2_add(i64x2_extmul_low_i32x4(x, w), i64x2_extmul_high_i32x4(x, w)));
        }
        i64x2_extract_lane::<0>(sum) + i64x2_extract_lane::<1>(sum)
    }
}

/// For browsers without SIMD: several numbers in one of 64 bits, with the same results
#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
mod packed {
    use super::{Active, Layer, Rows, LAYERS, MOST_EXPERTS, WIDEST};

    /// LAYERS again, every neuron alone: [neuron][k] holds the weight of output k, and that of output k + 8 times 2^32
    static mut WEIGHTS: [[[i64; 8]; WIDEST]; MOST_EXPERTS] = [[[0; 8]; WIDEST]; MOST_EXPERTS];
    const TOP: u64 = 0x8000_8000_8000_8000; // the highest bit of each of the four
    const ONE: u64 = 0x0001_0001_0001_0001;

    pub unsafe fn prepare(experts: usize) {
        for e in 0..experts {
            for j in 0..WIDEST {
                for k in 0..8 {
                    let w = |k: usize| LAYERS[e].w2[j / 2][k][j % 2] as i64;
                    WEIGHTS[e][j][k] = w(k) + (w(k + 8) << 32);
                }
            }
        }
    }

    /// `active.twos` holds the single neurons above 0 here
    pub unsafe fn update<const W: usize>(from: *const i16, to: *mut i16, rows: &Rows, active: &mut Active) {
        let four = |p: *const i16, at: usize| (p.add(at) as *const u64).read_unaligned();
        let ones = active.twos.as_mut_ptr();
        let mut n = 0;
        for block in 0..W / 16 {
            let mut a = [0u64; 4];
            for i in 0..4 {
                a[i] = four(from, block * 16 + 4 * i);
            }
            // The highest bits are added apart, so that nothing is carried into the next number
            for r in &rows.add[..rows.adds] {
                for i in 0..4 {
                    let b = four(*r, block * 16 + 4 * i);
                    a[i] = ((a[i] & !TOP) + (b & !TOP)) ^ ((a[i] ^ b) & TOP);
                }
            }
            for r in &rows.take[..rows.takes] {
                for i in 0..4 {
                    let b = four(*r, block * 16 + 4 * i);
                    a[i] = ((a[i] | TOP) - (b & !TOP)) ^ ((a[i] ^ !b) & TOP);
                }
            }
            for i in 0..4 {
                let at = block * 16 + 4 * i;
                (to.add(at) as *mut u64).write_unaligned(a[i]);
                let below = ((a[i] & TOP) >> 15) * 0xffff;
                let x = a[i] & !below;
                let above = ((x + (0x7fff - 1024) * ONE & TOP) >> 15) * 0xffff;
                let x = x & !above | above & (1024 * ONE);
                (active.values.as_mut_ptr().add(at) as *mut u64).write_unaligned(x);
                if x == 0 {
                    continue;
                }
                for k in 0..4 {
                    *ones.add(n) = (at + k) as u16;
                    n += (x >> (16 * k) & 0xffff != 0) as usize;
                }
            }
        }
        active.n = n;
    }

    pub unsafe fn forward(active: &Active, layer: &Layer) -> i64 {
        let e = (layer as *const Layer).offset_from(LAYERS.as_ptr()) as usize;
        let weights = &WEIGHTS[e];
        let mut t = [0i64; 8];
        for k in 0..8 {
            t[k] = layer.b2[k] as i64 + ((layer.b2[k + 8] as i64) << 32);
        }
        for i in 0..active.n {
            let j = *active.twos.get_unchecked(i) as usize;
            let (x, w) = (*active.values.get_unchecked(j) as i64, weights.get_unchecked(j));
            for k in 0..8 {
                t[k] = t[k].wrapping_add(x * w[k]);
            }
        }
        let mut sum = 0;
        for k in 0..8 {
            let low = t[k] as i32;
            let high = (t[k].wrapping_sub(low as i64) >> 32) as i32;
            sum += low.max(0) as i64 * layer.w3[k] as i64 + high.max(0) as i64 * layer.w3[k + 8] as i64;
        }
        sum
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod plain {
    use super::{Active, Layer, Rows};

    pub unsafe fn update<const W: usize>(from: *const i16, to: *mut i16, rows: &Rows, active: &mut Active) {
        let mut n = 0;
        for two in 0..W / 2 {
            let mut a = [0; 2];
            for i in 0..2 {
                let j = 2 * two + i;
                let mut x = *from.add(j);
                for r in &rows.add[..rows.adds] {
                    x = x.wrapping_add(*r.add(j));
                }
                for r in &rows.take[..rows.takes] {
                    x = x.wrapping_sub(*r.add(j));
                }
                *to.add(j) = x;
                a[i] = x.clamp(0, 1024);
                active.values[j] = a[i];
            }
            active.twos[n] = two as u16;
            n += (a[0] | a[1] != 0) as usize;
        }
        active.n = n;
    }

    pub unsafe fn forward(active: &Active, layer: &Layer) -> i64 {
        let mut t = layer.b2;
        for two in &active.twos[..active.n] {
            let two = *two as usize;
            let (x, y) = (active.values[2 * two] as i32, active.values[2 * two + 1] as i32);
            for (t, w) in t.iter_mut().zip(&layer.w2[two]) {
                *t += x * w[0] as i32 + y * w[1] as i32;
            }
        }
        weigh(&t, layer)
    }

    pub fn weigh(t: &[i32; 16], layer: &Layer) -> i64 {
        t.iter().zip(&layer.w3).map(|(t, w)| (*t).max(0) as i64 * *w as i64).sum()
    }
}

/// Twice (AVX2) or four times (AVX-512) as wide as the SIMD of the browser. Chosen when the program starts, by what the processor has.
#[cfg(target_arch = "x86_64")]
mod kernel {
    use super::{plain, Active, Layer, Rows, PLACES};
    use core::arch::x86_64::*;

    #[derive(Clone, Copy, PartialEq, PartialOrd)]
    pub enum Level {
        Plain,
        Avx2,
        Avx512,
    }
    pub static mut LEVEL: Level = Level::Plain;

    /// The best this processor can do
    pub fn best() -> Level {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt")) {
            Level::Plain
        } else if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vbmi2") && is_x86_feature_detected!("avx512vnni") {
            Level::Avx512
        } else {
            Level::Avx2
        }
    }

    pub unsafe fn update<const W: usize>(from: *const i16, to: *mut i16, rows: &Rows, active: &mut Active) {
        match LEVEL {
            Level::Avx512 => update_widest::<W>(from, to, rows, active),
            Level::Avx2 => update_wide::<W>(from, to, rows, active),
            Level::Plain => plain::update::<W>(from, to, rows, active),
        }
    }

    pub unsafe fn forward(active: &Active, layer: &Layer) -> i64 {
        match LEVEL {
            Level::Avx512 => forward_widest(active, layer),
            Level::Avx2 => forward_wide(active, layer),
            Level::Plain => plain::forward(active, layer),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,popcnt")]
    unsafe fn update_widest<const W: usize>(from: *const i16, to: *mut i16, rows: &Rows, active: &mut Active) {
        const N: usize = 16; // registers in a block: half of all
        let (zero, one) = (_mm512_setzero_si512(), _mm512_set1_epi16(1024));
        let (values, twos) = (active.values.as_mut_ptr(), active.twos.as_mut_ptr());
        let mut numbers = [0u16; 32];
        for i in 0..32 {
            numbers[i] = i as u16;
        }
        let mut places = _mm512_loadu_si512(numbers.as_ptr() as *const _);
        let mut n = 0;
        for block in 0..W / (32 * N) {
            let at = block * 32 * N;
            let mut a = [zero; N];
            for i in 0..N {
                a[i] = _mm512_loadu_si512(from.add(at + 32 * i) as *const _);
            }
            for r in &rows.add[..rows.adds] {
                for i in 0..N {
                    a[i] = _mm512_add_epi16(a[i], _mm512_loadu_si512(r.add(at + 32 * i) as *const _));
                }
            }
            for r in &rows.take[..rows.takes] {
                for i in 0..N {
                    a[i] = _mm512_sub_epi16(a[i], _mm512_loadu_si512(r.add(at + 32 * i) as *const _));
                }
            }
            for i in 0..N {
                _mm512_storeu_si512(to.add(at + 32 * i) as *mut _, a[i]);
                a[i] = _mm512_min_epi16(_mm512_max_epi16(a[i], zero), one);
                _mm512_storeu_si512(values.add(at + 32 * i) as *mut _, a[i]);
            }
            for i in 0..N / 2 {
                let some = _mm512_test_epi32_mask(a[2 * i], a[2 * i]) as u32 | (_mm512_test_epi32_mask(a[2 * i + 1], a[2 * i + 1]) as u32) << 16;
                _mm512_storeu_si512(twos.add(n) as *mut _, _mm512_maskz_compress_epi16(some, places));
                n += some.count_ones() as usize;
                places = _mm512_add_epi16(places, _mm512_set1_epi16(32));
            }
        }
        active.n = n;
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn forward_widest(active: &Active, layer: &Layer) -> i64 {
        // Four sums, because one alone would wait for its own last step
        let mut t = [_mm512_setzero_si512(); 4];
        t[0] = _mm512_loadu_si512(layer.b2.as_ptr() as *const _);
        let add = |t: __m512i, i: usize| {
            let two = *active.twos.get_unchecked(i) as usize;
            let a = _mm512_set1_epi32((active.values.as_ptr() as *const i32).add(two).read());
            _mm512_dpwssd_epi32(t, a, _mm512_loadu_si512(layer.w2.as_ptr().add(two) as *const _))
        };
        let mut i = 0;
        while i + 4 <= active.n {
            for k in 0..4 {
                t[k] = add(t[k], i + k);
            }
            i += 4;
        }
        while i < active.n {
            t[0] = add(t[0], i);
            i += 1;
        }
        let sum = _mm512_add_epi32(_mm512_add_epi32(t[0], t[1]), _mm512_add_epi32(t[2], t[3]));
        let (x, w) = (_mm512_max_epi32(sum, _mm512_setzero_si512()), _mm512_loadu_si512(layer.w3.as_ptr() as *const _));
        let (even, odd) = (_mm512_mul_epi32(x, w), _mm512_mul_epi32(_mm512_srli_epi64::<32>(x), _mm512_srli_epi64::<32>(w)));
        _mm512_reduce_add_epi64(_mm512_add_epi64(even, odd))
    }

    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn update_wide<const W: usize>(from: *const i16, to: *mut i16, rows: &Rows, active: &mut Active) {
        let (zero, one) = (_mm256_setzero_si256(), _mm256_set1_epi16(1024));
        let (values, twos) = (active.values.as_mut_ptr(), active.twos.as_mut_ptr());
        let mut n = 0;
        for block in 0..W / 64 {
            let mut a = [zero; 4];
            for i in 0..4 {
                a[i] = _mm256_loadu_si256(from.add(block * 64 + 16 * i) as *const __m256i);
            }
            for r in &rows.add[..rows.adds] {
                for i in 0..4 {
                    a[i] = _mm256_add_epi16(a[i], _mm256_loadu_si256(r.add(block * 64 + 16 * i) as *const __m256i));
                }
            }
            for r in &rows.take[..rows.takes] {
                for i in 0..4 {
                    a[i] = _mm256_sub_epi16(a[i], _mm256_loadu_si256(r.add(block * 64 + 16 * i) as *const __m256i));
                }
            }
            for i in 0..4 {
                let at = block * 64 + 16 * i;
                _mm256_storeu_si256(to.add(at) as *mut __m256i, a[i]);
                let v = _mm256_min_epi16(_mm256_max_epi16(a[i], zero), one);
                _mm256_storeu_si256(values.add(at) as *mut __m256i, v);
                let mask = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero))) & 255;
                let places = _mm_loadu_si128(PLACES[mask as usize].as_ptr() as *const __m128i);
                _mm_storeu_si128(twos.add(n) as *mut __m128i, _mm_add_epi16(places, _mm_set1_epi16((at / 2) as i16)));
                n += mask.count_ones() as usize;
            }
        }
        active.n = n;
    }

    #[target_feature(enable = "avx2")]
    unsafe fn forward_wide(active: &Active, layer: &Layer) -> i64 {
        let b2 = layer.b2.as_ptr() as *const __m256i;
        let (mut low, mut high) = (_mm256_loadu_si256(b2), _mm256_loadu_si256(b2.add(1)));
        for i in 0..active.n {
            let two = *active.twos.get_unchecked(i) as usize;
            let a = _mm256_set1_epi32((active.values.as_ptr() as *const i32).add(two).read());
            let w = layer.w2.as_ptr().add(two) as *const __m256i;
            low = _mm256_add_epi32(low, _mm256_madd_epi16(a, _mm256_loadu_si256(w)));
            high = _mm256_add_epi32(high, _mm256_madd_epi16(a, _mm256_loadu_si256(w.add(1))));
        }
        let mut t = [0i32; 16];
        _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, low);
        _mm256_storeu_si256(t.as_mut_ptr().add(8) as *mut __m256i, high);
        plain::weigh(&t, layer)
    }
}

/// Bit i: square i differs
#[cfg(target_feature = "simd128")]
unsafe fn differ(a: &Board, b: &Board) -> u32 {
    use core::arch::wasm32::*;
    let half = |i| i8x16_bitmask(i8x16_ne(v128_load((a.as_ptr() as *const v128).add(i)), v128_load((b.as_ptr() as *const v128).add(i)))) as u32;
    half(0) | half(1) << 16
}
#[cfg(target_arch = "x86_64")]
unsafe fn differ(a: &Board, b: &Board) -> u32 {
    use core::arch::x86_64::*;
    let load = |x: &Board, i| _mm_loadu_si128((x.as_ptr() as *const __m128i).add(i));
    let same = |i| _mm_movemask_epi8(_mm_cmpeq_epi8(load(a, i), load(b, i))) as u32;
    !(same(0) | same(1) << 16)
}
#[cfg(not(any(target_feature = "simd128", target_arch = "x86_64")))]
unsafe fn differ(a: &Board, b: &Board) -> u32 {
    let mut mask = 0;
    for i in 0..32 {
        mask |= ((a[i] != b[i]) as u32) << i;
    }
    mask
}

/// The clamped first layer of this board into ACTIVE; its sums are kept at `ply`. Returns the two sums of the table
unsafe fn first_layer<const W: usize>(board: &Board, ply: usize) -> (i32, i32) {
    let w1 = FILE.0.as_ptr() as *const i16;
    // The last position at this depth, or the one two moves before: whichever is closer
    let mut from = &KEPT[ply];
    let mut mask = differ(board, &from.board);
    if ply >= 2 {
        let other = differ(board, &KEPT[ply - 2].board);
        if other.count_ones() < mask.count_ones() {
            from = &KEPT[ply - 2];
            mask = other;
        }
    }
    let (mut full, mut empty) = (from.full, from.empty);
    let mut rows = Rows { add: [w1; 32], take: [w1; 32], adds: 0, takes: 0 };
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        for (p, sign) in [(from.board[i], -1), (board[i], 1)] {
            if p == 0 {
                continue;
            }
            // Their pieces are seen from their side
            let (kind, square, value) = if p > 0 { (p as usize - 1, i, sign) } else { ((1 - p) as usize, 31 - i, -sign) };
            full += value * TABLE[0][kind & 1][square];
            empty += value * TABLE[1][kind & 1][square];
            let row = w1.add((kind * 32 + i) * W);
            if sign > 0 {
                rows.add[rows.adds] = row;
                rows.adds += 1;
            } else {
                rows.take[rows.takes] = row;
                rows.takes += 1;
            }
        }
    }
    let from = from.first.as_ptr();
    let to = &mut KEPT[ply];
    update::<W>(from, to.first.as_mut_ptr(), &rows, &mut ACTIVE);
    to.board = *board;
    to.full = full;
    to.empty = empty;
    (full, empty)
}

/// The score for the side to move. ply: where to keep the sums, any number up to MAX_PLY
pub(crate) unsafe fn evaluate_at(board: &Board, ply: usize) -> i32 {
    let (full, empty) = if WIDTH == 512 { first_layer::<512>(board, ply) } else { first_layer::<1024>(board, ply) };
    let p = Pos::new(board);
    let (pieces, king) = (p.pieces() as i32, p.kings != 0);
    // As expert_of in makhos/engine/alphabeta.py
    let phase = (pieces > 7) as usize + (pieces > 9) as usize + (pieces > 12) as usize;
    let expert = if EXPERTS == 1 { 0 } else { phase + 4 * (EXPERTS == 8 && king) as usize };
    let extra = forward(&ACTIVE, &LAYERS[expert]);
    let table = (full as i64 * pieces as i64 + empty as i64 * (16 - pieces) as i64 + (1 << 15)) >> 16;
    (table + ((100 * extra + (1 << 31)) >> 32)) as i32
}

pub(crate) unsafe fn evaluate(board: &Board) -> i32 {
    evaluate_at(board, MAX_PLY)
}

/// The score of a quiet position with a move, if it was evaluated lately
pub(crate) unsafe fn remembered(key: i64) -> Option<i32> {
    let seen = SEEN[key as usize & (SEEN.len() - 1)];
    (seen.0 == key).then_some(seen.1)
}

/// Only for quiet positions with a move: the search relies on it
pub(crate) unsafe fn remember(key: i64, score: i32) {
    SEEN[key as usize & (SEEN.len() - 1)] = (key, score);
}

pub(crate) unsafe fn hash(board: &Board) -> i64 {
    let p = Pos::new(board);
    let (mut h, mut left) = (0, p.me | p.opp);
    while left != 0 {
        let i = left.trailing_zeros() as usize & 31;
        left &= left - 1;
        h ^= ZOBRIST[i][(board[i] + 2) as usize];
    }
    h
}

// ---------------------------------------------------------------- for JavaScript

/// Write the file of a network here, then call set_net
#[no_mangle]
pub extern "C" fn net_ptr() -> *const u8 {
    core::ptr::addr_of!(FILE) as *const u8
}

/// The most bytes such a file can have
#[no_mangle]
pub extern "C" fn net_room() -> usize {
    ROOM
}

/// Take the network that was written to net_ptr, `length` bytes. Returns its width, or 0 if no network has that length
#[no_mangle]
pub extern "C" fn set_net(length: usize) -> usize {
    for width in [512, WIDEST] {
        for experts in [1, 4, MOST_EXPERTS] {
            if length == net_size(width) + (experts - 1) * layer_size(width) {
                unsafe { unpack(width, experts) }
                return width;
            }
        }
    }
    0
}

/// The same for the native engine
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn load(file: &[u8]) -> bool {
    file.len() <= ROOM && {
        unsafe { FILE.0[..file.len()].copy_from_slice(file) }
        set_net(file.len()) != 0
    }
}

/// The widest instructions of this processor. wanted: "plain" or "avx2" to do with less, for tests
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn choose_kernel(_wanted: &str) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use kernel::Level::*;
        let most = match _wanted {
            "plain" => Plain,
            "avx2" => Avx2,
            _ => Avx512,
        };
        let best = kernel::best();
        kernel::LEVEL = if best < most { best } else { most };
    }
}

unsafe fn unpack(width: usize, experts: usize) {
    WIDTH = width;
    EXPERTS = experts;
    let file = FILE.0.as_ptr();
    let after = file.add(129 * width * 2 + layer_size(width)); // behind the first expert
    TABLE = *(after as *const _);
    ZOBRIST = *(after.add(128 * 4) as *const _);
    for e in 0..experts {
        // The first expert stands before the table, the others follow at the end
        let at = if e == 0 { after.sub(layer_size(width)) } else { file.add(net_size(width) + (e - 1) * layer_size(width)) };
        let (w2, layer) = (at as *const i16, &mut LAYERS[e]);
        for k in 0..16 {
            for j in 0..width {
                layer.w2[j / 2][k][j % 2] = *w2.add(k * width + j);
            }
        }
        layer.b2 = *(w2.add(16 * width) as *const _);
        layer.w3 = *(w2.add(16 * width + 32) as *const _);
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
    kernel::prepare(experts);
    SEEN = [(0, 0); 1 << 14];
    // The empty board: only b1
    let b1 = (file as *const i16).add(128 * width);
    for kept in KEPT.iter_mut() {
        kept.board = [0; 32];
        (kept.full, kept.empty) = (0, 0);
        core::ptr::copy_nonoverlapping(b1, kept.first.as_mut_ptr(), width);
    }
}
