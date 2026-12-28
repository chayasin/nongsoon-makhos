//! The exact endgame tables of the native engine: tablebase_5.npy (makhos/engine/tablebase.py) and the 70 files with
//! every 6-piece position (makhos/engine/tablebase6.py). The files are mapped into memory, not read: only the pages in use
//! are loaded, and all processes share them.
use crate::table::{Pos, INVALID};
use crate::{clock, Board, WIN};
use std::fs::File;
use std::io;
use std::path::Path;

/// BINOM[n][k]: ways to choose k of n squares
const BINOM: [[usize; 7]; 33] = {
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

// ---------------------------------------------------------------- mapping

#[cfg(windows)]
mod system {
    use std::os::windows::io::AsRawHandle;
    use std::{ffi::c_void, fs::File, ptr::null};

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(file: *mut c_void, security: *const c_void, protect: u32, high: u32, low: u32, name: *const u16) -> *mut c_void;
        fn MapViewOfFile(mapping: *mut c_void, access: u32, high: u32, low: u32, bytes: usize) -> *const u8;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    /// The whole file, readable until the process ends; null if that fails
    pub fn map(file: &File, _length: usize) -> *const u8 {
        const PAGE_READONLY: u32 = 2;
        const FILE_MAP_READ: u32 = 4;
        unsafe {
            let mapping = CreateFileMappingW(file.as_raw_handle() as _, null(), PAGE_READONLY, 0, 0, null());
            if mapping.is_null() {
                return null();
            }
            let at = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
            CloseHandle(mapping); // the view keeps it open
            at
        }
    }
}

#[cfg(unix)]
mod system {
    use std::os::fd::AsRawFd;
    use std::{ffi::c_void, fs::File, ptr::null, ptr::null_mut};

    extern "C" {
        // the offset is an off_t, 64 bits wide on 64-bit systems, the only ones this is built for
        fn mmap(at: *mut c_void, length: usize, protect: i32, flags: i32, file: i32, offset: i64) -> *mut c_void;
    }
    #[cfg(not(target_pointer_width = "64"))]
    compile_error!("the native engine needs a 64-bit system");

    /// The whole file, readable until the process ends; null if that fails
    pub fn map(file: &File, length: usize) -> *const u8 {
        const PROT_READ: i32 = 1;
        const MAP_SHARED: i32 = 1;
        let at = unsafe { mmap(null_mut(), length, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0) };
        if at as isize == -1 { null() } else { at as *const u8 }
    }
}

/// An .npy file with one row of int8
fn open(path: &Path, numbers: usize) -> io::Result<&'static [i8]> {
    let wrong = |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {what}", path.display()));
    let file = File::open(path).map_err(|e| wrong(&e.to_string()))?;
    let length = file.metadata()?.len() as usize;
    if length < 10 {
        return Err(wrong("too short"));
    }
    let at = system::map(&file, length);
    if at.is_null() {
        return Err(wrong(&format!("cannot be mapped: {}", io::Error::last_os_error())));
    }
    // Sound as long as nobody shortens or rewrites the file; the tables are finished
    let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(at, length) };
    let start = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let head = bytes.get(10..start).map(String::from_utf8_lossy).unwrap_or_default();
    if &bytes[..8] != b"\x93NUMPY\x01\x00" || !head.contains("'descr': '|i1'") {
        return Err(wrong("not an array of int8")); // no class needs int16: the longest win takes 106 plies
    }
    if length - start != numbers {
        return Err(wrong("not the right size"));
    }
    Ok(unsafe { std::slice::from_raw_parts(at.add(start) as *const i8, numbers) })
}

// ---------------------------------------------------------------- up to 5 pieces

static mut FIVE: &[i8] = &[];

const OFFSETS: [usize; 7] = {
    let mut t = [0; 7];
    let mut n = 2;
    while n < 6 {
        t[n + 1] = t[n] + (BINOM[32][n] << (2 * n));
        n += 1;
    }
    t
};

pub fn open5(path: &str) -> io::Result<()> {
    let numbers = open(Path::new(path), OFFSETS[6])?;
    unsafe { FIVE = numbers }
    Ok(())
}

pub fn ready5() -> bool {
    unsafe { !FIVE.is_empty() }
}

/// The number of tablebase.py for a legal position with 2 to 5 pieces
pub(crate) fn lookup5(p: Pos) -> i32 {
    let n = p.pieces() as usize;
    let (rank, code) = p.index();
    unsafe { FIVE[OFFSETS[n] + (rank << (2 * n)) + code] as i32 }
}

// ---------------------------------------------------------------- 6 pieces

static mut SIX: [[[&[i8]; 6]; 6]; 6] = [[[&[]; 6]; 6]; 6]; // [my men][my kings][their men]; the rest are their kings
static mut READY6: bool = false;

fn class_size(a: usize, b: usize, c: usize, d: usize) -> usize {
    let n = 32 - a - c;
    BINOM[28][a] * BINOM[28][c] * BINOM[n][b] * BINOM[n - b][d]
}

/// All 70 files or an error: with a part of them the results would depend on what is missing
pub fn open6(folder: &str) -> io::Result<()> {
    for a in 0..6 {
        for b in 0..6 - a {
            for c in 0..=6 - a - b {
                let d = 6 - a - b - c;
                if a + b == 0 || c + d == 0 {
                    continue;
                }
                let path = Path::new(folder).join(format!("6_{a}_{b}_{c}_{d}.npy"));
                unsafe { SIX[a][b][c] = open(&path, class_size(a, b, c, d))? };
            }
        }
    }
    unsafe { READY6 = true }
    Ok(())
}

/// All values of an ending, in the order of tablebase6.py
pub(crate) fn values6(a: usize, b: usize, c: usize) -> &'static [i8] {
    unsafe { SIX[a][b][c] }
}

/// How many squares of a set lie before square s
fn before(set: u32, s: u32) -> usize {
    (set & ((1u32 << s) - 1)).count_ones() as usize
}

/// Order of a set among all sets with as many squares; place: the number of a square
fn rank(mut set: u32, place: impl Fn(u32) -> usize) -> usize {
    let (mut sum, mut i) = (0, 0);
    while set != 0 {
        i += 1;
        sum += BINOM[place(set.trailing_zeros())][i];
        set &= set - 1;
    }
    sum
}

/// Six pieces, and the files are there
pub(crate) fn covers(board: &Board) -> bool {
    unsafe { READY6 && Pos::new(board).pieces() == 6 }
}

/// Like the number for 5 pieces: 0 draw, k > 0 wins in k plies, -(k+1) loses in k plies, INVALID for an impossible position
pub(crate) fn lookup6(board: &Board) -> i32 {
    let p = Pos::new(board);
    if !p.legal() {
        return INVALID;
    }
    // `locate` in tablebase6.py
    let (men, kings, their_men, their_kings) = (p.me & !p.kings, p.me & p.kings, p.opp & !p.kings, p.opp & p.kings);
    let [a, b, c, d] = [men, kings, their_men, their_kings].map(|x| x.count_ones() as usize);
    let free = !(men | their_men);
    let n = 32 - a - c;
    let i = rank(men, |s| s as usize - 4) * BINOM[28][c] + rank(their_men, |s| s as usize);
    let i = i * BINOM[n][b] + rank(kings, |s| before(free, s));
    let i = i * BINOM[n - b][d] + rank(their_kings, |s| before(free & !kings, s));
    match unsafe { SIX[a][b][c][i] } as i32 {
        127 => INVALID,
        v if v > 0 => 2 * v - 1,
        v if v < 0 => 2 * v + 1,
        _ => 0,
    }
}

// ---------------------------------------------------------------- 6 pieces in the search

/// A win that may take too long: better than any judgement of the network, worse than every sure win
pub(crate) const LONG_WIN: i32 = 3000;

/// The score of a position with 6 pieces inside the search, as the search counts it; None: not known
pub(crate) fn score6(board: &Board, ply: i32) -> Option<i32> {
    if !covers(board) {
        return None;
    }
    let (p, v) = (Pos::new(board), lookup6(board));
    if v == INVALID {
        return None;
    }
    // Reached by a capture, the count starts anew. Otherwise the root had 6 pieces too, and this is a move from it
    let clock = if ply == 1 { clock::at(p, ply) } else { 0 };
    let plies = if v > 0 { v } else { -v - 1 };
    let sure = clock + plies < clock::PLIES;
    Some(match (v.signum(), sure) {
        (0, _) => 0,
        (1, true) => WIN - ply - plies,
        (1, false) => LONG_WIN - ply - plies,
        (_, true) => -WIN + ply + plies,
        (_, false) => -LONG_WIN + ply + plies,
    })
}

