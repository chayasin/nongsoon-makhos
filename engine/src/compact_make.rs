//! Makes the file of compact.rs from the 70 files of tablebase6.py, and compares every position with them.
//!     makhos --make-compact tablebase_5.npy table6 out.bin [endings to try, such as 2_1_2_1]     only the native engine; two threads
//!     makhos --check-compact tablebase_5.npy table6 file
use crate::compact::*;
use crate::{compact, files};
use std::io;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

const THREADS: usize = 2;
const SAMPLE: u32 = 16 << 20; // places of an ending that the weights learn from

/// The opposite of Reader
struct Writer {
    bytes: Vec<u8>,
    low: u64,
    range: u32,
}

impl Writer {
    fn new() -> Writer {
        Writer { bytes: Vec::new(), low: 0, range: u32::MAX }
    }

    /// Adds what does not fit into 32 bits to the bytes already written
    fn carry(&mut self) {
        if self.low >> 32 != 0 {
            for b in self.bytes.iter_mut().rev() {
                *b = b.wrapping_add(1);
                if *b != 0 {
                    break;
                }
            }
            self.low &= 0xffff_ffff;
        }
    }

    fn write(&mut self, (likely, chance): (bool, u32), yes: bool) {
        let bound = (self.range >> 16) * chance;
        if likely == yes {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        while self.range < 1 << 24 {
            self.carry();
            self.bytes.push((self.low >> 24) as u8);
            self.low = self.low << 8 & 0xffff_ffff;
            self.range <<= 8;
        }
    }

    /// The shortest number inside the last range; zeros at its end are left out
    fn finish(mut self) -> Vec<u8> {
        for zeros in (0..=32).rev().step_by(8) {
            let up = ((self.low + (1u64 << zeros) - 1) >> zeros) << zeros;
            if up < self.low + self.range as u64 {
                self.low = up;
                break;
            }
        }
        self.carry();
        self.bytes.extend((self.low as u32).to_be_bytes());
        while self.bytes.last() == Some(&0) {
            self.bytes.pop();
        }
        self.bytes
    }
}
impl Bits for Writer {
    fn bit(&mut self, guess: (bool, u32), bit: bool) -> bool {
        self.write(guess, bit);
        bit
    }
}

/// 0 loss, 1 draw, 2 win
fn truth(stored: i8) -> u8 {
    (stored.signum() + 1) as u8
}

/// Calls visit(signs, result) for every stored position of a block
fn through(class: &Class, values: &[i8], number: u32, mut visit: impl FnMut(&Signs, u8)) {
    let (from, mut known, mut last, mut men) = (number * class.block, [3u8; BLOCK as usize], 3, Men::none());
    class.walk(from, class.block, |at, p| {
        known[at] = if p.can_capture() {
            4
        } else {
            let s = signs(class, from, p, &known, last, &mut men);
            last = truth(values[from as usize + at]);
            visit(&s, last);
            last
        };
    });
}

/// Runs `job` for all numbers below n, a few at a time
fn share<T: Send>(n: u32, step: u32, job: impl Fn(u32) -> T + Sync) -> Vec<T> {
    let (next, found) = (AtomicU32::new(0), Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| loop {
                let from = next.fetch_add(step, Relaxed);
                if from >= n {
                    break;
                }
                for i in from..(from + step).min(n) {
                    let x = job(i);
                    found.lock().unwrap().push((i, x));
                }
            });
        }
    });
    let mut found = found.into_inner().unwrap();
    found.sort_by_key(|x| x.0);
    found.into_iter().map(|x| x.1).collect()
}

/// The result all stored positions have, if there is only one
fn only_result(class: &Class, values: &[i8]) -> Option<u8> {
    let seen = AtomicU32::new(0);
    share(class.places.div_ceil(1 << 16), 1, |i| {
        if seen.load(Relaxed).count_ones() < 2 {
            let from = i << 16;
            class.walk(from, 1 << 16, |at, p| {
                if !p.can_capture() {
                    seen.fetch_or(1 << truth(values[from as usize + at]), Relaxed);
                }
            });
        }
    });
    let seen = seen.into_inner();
    (seen.count_ones() < 2).then_some(seen.trailing_zeros() as u8)
}

fn chance(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Logistic regression, one table of weights after the other, a few times over
fn learn(class: &Class, values: &[i8]) -> Model {
    let blocks = class.places.div_ceil(class.block);
    let every = (class.places / SAMPLE).max(1);
    let sample: Vec<(Signs, u8)> = share(blocks.div_ceil(every), 64, |i| {
        let mut found = Vec::new();
        // spread over the ending, but not in step with its order
        let number = (i * every + (i.wrapping_mul(0x9e37_79b1) >> 8) % every).min(blocks - 1);
        through(class, values, number, |s, r| found.push((*s, r)));
        found
    }).into_iter().flatten().collect();
    let mut model = Model { first: 0, base: [0; 2], weights: vec![[0; 2]; WEIGHTS] };
    let fits: Vec<(i16, Vec<f32>)> = share(2, 1, |question| {
        let yes = |r: u8| if question == 0 { r == 2 } else { r == 1 };
        let rows: Vec<&(Signs, u8)> = sample.iter().filter(|x| question == 0 || x.1 < 2).collect();
        let n = rows.iter().filter(|x| yes(x.1)).count() as f32;
        let base = ((n + 0.5) / (rows.len() as f32 - n + 0.5)).ln();
        let mut sums = vec![base; rows.len()];
        let mut weights = vec![0f32; WEIGHTS];
        for round in 0..5 {
            let mut at = 0;
            for k in 0..K {
                let mut slope = vec![(0f32, 0f32); TABLES[k]];
                for (x, sum) in rows.iter().zip(&sums) {
                    let p = chance(*sum);
                    let t = &mut slope[x.0[k] as usize];
                    t.0 += yes(x.1) as u8 as f32 - p;
                    t.1 += p * (1.0 - p);
                }
                let mut change = vec![0f32; TABLES[k]];
                for (i, (g, h)) in slope.iter().enumerate() {
                    let old = weights[at + i];
                    let mut new = (old + ((g - 0.3 * old) / (h + 0.3)).clamp(-2.0, 2.0)).clamp(-7.9, 7.9);
                    if round == 4 {
                        new = (new * 16.0).round() / 16.0;
                    }
                    weights[at + i] = new;
                    change[i] = new - old;
                }
                for (x, sum) in rows.iter().zip(&mut sums) {
                    *sum += change[x.0[k] as usize];
                }
                at += TABLES[k];
            }
        }
        ((base * 16.0).round() as i16, weights)
    });
    for (q, (base, weights)) in fits.iter().enumerate() {
        model.base[q] = *base;
        for (w, x) in model.weights.iter_mut().zip(weights) {
            w[q] = (x * 16.0).round() as i8;
        }
    }
    model
}

fn pack(class: &Class, model: &Model, values: &[i8], number: u32) -> Vec<u8> {
    let mut w = Writer::new();
    if !model.weights.is_empty() {
        through(class, values, number, |s, r| {
            w.write(guess(model.sum(s, 0)), r == 2);
            if r < 2 {
                w.write(guess(model.sum(s, 1)), r == 1);
            }
        });
    }
    w.finish()
}

pub(crate) fn make(names: &[String]) -> io::Result<()> {
    files::open5(&names[0])?;
    files::open6(&names[1])?;
    let (mut models, mut lengths, mut body) = (Vec::new(), Vec::new(), Vec::new());
    let tried = &names[3..];
    for class in &LISTED {
        let ([a, b, c, d], begin) = (class.kinds, Instant::now());
        let name = format!("{a}_{b}_{c}_{d}");
        if !tried.is_empty() && !tried.contains(&name) {
            continue;
        }
        let (values, blocks) = (files::values6(a, b, c), class.places.div_ceil(class.block));
        let model = match only_result(class, values) {
            Some(r) if r != 1 => Model { first: 0, base: [if r == 2 { 1 } else { -1 }, 0], weights: Vec::new() },
            _ => learn(class, values),
        };
        let packed = if model.weights.is_empty() { Vec::new() } else { share(blocks, 64, |i| pack(class, &model, values, i)) };
        let size: usize = packed.iter().map(Vec::len).sum();
        for p in packed {
            lengths.push(u8::try_from(p.len()).expect("a block is too long"));
            body.extend(p);
        }
        println!("{name}: {} places, {blocks} blocks of {}, {size} bytes, {:.0} s", class.places, class.block, begin.elapsed().as_secs_f64());
        models.push(model);
    }
    if !tried.is_empty() {
        return Ok(());
    }
    let mut head = Writer::new();
    read_models(&mut head, &mut models);
    println!("weights: {} bytes", head.bytes.len());
    // the weights and the lengths are one stream
    read_lengths(&mut head, &mut lengths);
    let head = head.finish();
    let mut file = MAGIC.to_vec();
    for x in [lengths.len(), head.len(), body.len(), 0] {
        file.extend((x as u32).to_le_bytes());
    }
    let rest = [head.as_slice(), &body].concat();
    file.extend(checksum(&rest).to_le_bytes());
    file.extend(rest);
    println!("weights and lengths: {} bytes, blocks: {}, file: {}", head.len(), body.len(), file.len());
    std::fs::write(&names[2], file)
}

/// Every stored position from its block, then every other one as the engine looks it up
pub(crate) fn check(names: &[String]) -> io::Result<()> {
    files::open5(&names[0])?;
    files::open6(&names[1])?;
    compact::load(&std::fs::read(&names[2])?)?;
    let (mut seen, mut wrong) = (0, 0);
    for want_stored in [true, false] {
        for code in 0..216 {
            let (a, b, c) = (code / 36, code / 6 % 6, code % 6);
            let Some(d) = 6usize.checked_sub(a + b + c) else { continue };
            if a + b == 0 || c + d == 0 || stored(a, b, c, d) != want_stored {
                continue;
            }
            let (values, class, begin) = (files::values6(a, b, c), shape(a, b, c, d), Instant::now());
            let right = |r: i32, place: u32| r == values[place as usize].signum() as i32;
            let (mut n, mut bad) = (0u64, 0u64);
            if want_stored {
                for (m, w) in share(class.places.div_ceil(class.block), 256, |i| compact::block(a, b, c, i, &right)) {
                    (n, bad) = (n + m, bad + w);
                }
            } else {
                // one thread: the engine keeps its unpacked blocks in one place
                class.walk(0, class.places, |at, p| {
                    n += 1;
                    bad += !right(compact::result(p), at as u32) as u64;
                });
            }
            println!("{a}_{b}_{c}_{d}: {n} positions, {bad} wrong, {:.0} s", begin.elapsed().as_secs_f64());
            (seen, wrong) = (seen + n, wrong + bad);
        }
    }
    println!("{seen} positions, {wrong} wrong");
    if wrong > 0 { Err(io::Error::other("the file is wrong")) } else { Ok(()) }
}
