//! The engine as a program for self-play and matches. It speaks the protocol of makhos/engine/rust.mjs.
//!
//!     makhos net.bin tablebase_5.npy [folder of the 6-piece files, or the compact file] [--plain or --avx2] [--memory=MB] [--cache=20] [--threads=1] [--harvest=N [--bounds]]
//!
//! Requests on stdin, answers on stdout, little endian:
//!   request   kind (0 search, 1 analyse, 2 reset, 3 look up, 4 search), depth, nodes, number of earlier boards,
//!             milliseconds (0: no limit): int32 x 5; the board; the earlier boards
//!   answer    search: action, score, depth, nodes: int32 x 4.  analyse: n, then n scores, then n boards.  reset: 0.
//!             look up: the number of tablebase.py, 127 for a position that is in no table.
//!             4: as 0, then the board after the move, in the view of the asked one
//!   request 5 proves (src/prove.rs): depth 1 asks "does the side to move win?", -1 "does it lose?"; nodes in thousands.
//!             answer: 1 yes, -1 no, 0 not found out; thousands of nodes used. 6: forget what was proven; answers 0, 0.
//!             7, after 5: the board after the move that decides it, seen by the other side; depth 1 if the side to move attacks, else -1
//!   request 8, only with --harvest: as 4, then n, then n positions from inside the search, see harvest.rs: the board, then
//!             score, depth, nodes, ply, kind: int32 x 5
//!   request 9: each of the boards by itself, with an empty table: action, score, depth, nodes of all, then for all how many positions
//!             of the harvest (0 without --harvest), then those as in request 8
//!   kind + 16, for 0, 1 and 4: judge the moves first, then choose how deep (LOOKS in lib.rs). For Master only; without it everybody
//!             searches as always. A change of it forgets the earlier searches
//!   request 10: from now on a draw is worth `depth` hundredths of a man to the side to move of a search, and the opposite to the other. Answers 0.
//!   Before the first request it sends 1: the files are read.
//! The compact file (compact.rs, made by compact_make.rs) only tells who wins with 6 pieces, not how fast.
//! --plain: without AVX2 and AVX-512, --avx2: without AVX-512, for tests; otherwise the program takes what the processor has. --memory: for proofs, 256 if not given.
//! --cache: remembers 2 to this power positions, 16 bytes each. 20 as in the browser; more helps searches of a second or longer.
//! --games: plays training games by itself instead of answering, see games.rs.
//! --threads: processes that search together, see cores.rs; then the same search is not the same twice.
//! --harvest=N: request 8 is allowed and gives exact scores at least N deep. --bounds: and limits too.
use crate::{all_moves, best_move, compact, compact_make, cores, files, games, harvest, memory, network, prove::Prover, reset, set_looks, style, table, Board, BEST, DRAW, LOOKS, MAX_PREVIOUS};
use crate::table::Pos;
use std::io::{self, Read, Write};
use std::sync::OnceLock;
use std::time::Instant;

pub(crate) const HEAD: usize = 20; // bytes of a request before the boards
const LOOK: i32 = 16; // added to the kind of a request

/// Milliseconds, as performance.now() for the browser
pub(crate) unsafe fn now() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

pub(crate) fn main() {
    // The search needs more stack than the main thread of Windows has
    let done = std::thread::Builder::new().stack_size(64 << 20).spawn(run).map(|t| t.join());
    let error = match done {
        Ok(Ok(Ok(()))) => return,
        Ok(Ok(Err(e))) => e.to_string(),
        _ => "it crashed".into(),
    };
    eprintln!("makhos: {error}");
    std::process::exit(1);
}

fn wrong(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

fn run() -> io::Result<()> {
    let (options, names): (Vec<String>, Vec<String>) = std::env::args().skip(1).partition(|a| a.starts_with("--"));
    if names.len() >= 3 && options == ["--make-compact"] {
        return compact_make::make(&names);
    }
    if names.len() == 3 && options == ["--check-compact"] {
        return compact_make::check(&names);
    }
    let option = |name: &str| options.iter().find_map(|o| o.strip_prefix(name));
    let number = |name: &str, usual: usize| option(name).map_or(Some(usual), |x| x.parse().ok());
    let bits = number("--cache=", 20).filter(|b| (10..=28).contains(b));
    let threads = number("--threads=", 1).filter(|n| (1..=64).contains(n));
    let least = number("--harvest=", 0); // 0: no harvest
    let bounds = options.iter().any(|o| o == "--bounds");
    let known = |o: &String| o == "--look" || o == "--plain" || o == "--avx2" || o == "--bounds" || ["--memory=", "--cache=", "--threads=", "--helper=", "--harvest=", "--games=", "--nodes=", "--seconds=", "--seed=", "--count=", "--blunder=", "--starts="].iter().any(|n| o.starts_with(n));
    let (Some(bits), Some(threads), Some(least), Some(megabytes), true) = (bits, threads, least, number("--memory=", 256), (2..=3).contains(&names.len()) && options.iter().all(known)) else {
        return Err(wrong("net.bin tablebase_5.npy [folder of the 6-piece files, or the compact file] [--plain or --avx2] [--memory=MB] [--cache=10 to 28] [--threads=1 to 64] [--harvest=N [--bounds]]"));
    };
    if !network::load(&std::fs::read(&names[0])?) {
        return Err(wrong("the network does not fit this engine"));
    }
    network::choose_kernel(options.iter().find(|o| *o == "--plain" || *o == "--avx2").map_or("", |o| &o[2..]));
    let mut prover = None;
    files::open5(&names[1])?;
    match names.get(2) {
        Some(file) if std::path::Path::new(file).is_file() => compact::load(&std::fs::read(file)?)?,
        Some(folder) => files::open6(folder)?,
        None => {}
    }
    if let Some(which) = option("--helper=") {
        return help(which, bits as u32);
    }
    unsafe { memory::use_own(if threads == 1 { bits as u32 } else { 10 }) } // several share theirs
    if let Some(out) = option("--games=") {
        let bad = || wrong("--games=OUT needs --nodes, --seconds and --seed, see games.rs");
        let starts = option("--starts=").map(std::fs::read).transpose()?.unwrap_or_default();
        let job = games::Job {
            out: out.into(),
            nodes: option("--nodes=").and_then(|x| x.parse().ok()).ok_or_else(bad)?,
            seconds: option("--seconds=").and_then(|x| x.parse().ok()).ok_or_else(bad)?,
            count: number("--count=", usize::MAX).ok_or_else(bad)?,
            seed: option("--seed=").and_then(|x| x.parse().ok()).ok_or_else(bad)?,
            blunder: option("--blunder=").map_or(Some(0.05), |x| x.parse().ok()).ok_or_else(bad)?,
            starts: starts.chunks_exact(32).map(|b| std::array::from_fn(|i| b[i] as i8)).collect(),
        };
        unsafe { set_looks(options.iter().any(|o| o == "--look")) }
        let (games, positions) = games::run(&job)?;
        println!("{{\"games\":{games},\"positions\":{positions}}}");
        return Ok(());
    }
    let mut helpers = cores::Helpers::start(threads - 1, bits as u32)?;
    let (mut input, mut output) = (io::stdin().lock(), io::stdout().lock());
    output.write_all(&1i32.to_le_bytes())?;
    output.flush()?;
    let mut head = [0u8; HEAD];
    loop {
        match input.read_exact(&mut head) {
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()), // nobody asks any more
            other => other?,
        }
        let number = |i: usize| i32::from_le_bytes(head[4 * i..4 * i + 4].try_into().unwrap());
        let (kind, looks) = (number(0) & !LOOK, number(0) & LOOK != 0);
        let count = number(3) as usize;
        if count > MAX_PREVIOUS {
            return Err(wrong("too many earlier boards"));
        }
        let mut boards = vec![[0i8; 32]; count + 1];
        for board in &mut boards {
            let mut bytes = [0u8; 32];
            input.read_exact(&mut bytes)?;
            *board = bytes.map(|b| b as i8);
            if board.iter().any(|p| !(-2..=2).contains(p)) {
                return Err(wrong("not a board"));
            }
        }
        if matches!(kind, 5..=7) {
            let prover = prover.get_or_insert_with(|| Prover::new(megabytes));
            if kind == 7 {
                output.write_all(&prover.answer(&boards[0], number(1) > 0).map(|p| p as u8))?;
                output.flush()?;
                continue;
            }
            let mut said = [0, 0];
            if kind == 5 {
                said[0] = prover.prove(&boards[0], number(1) > 0, number(2) as u64 * 1000);
                said[1] = (prover.nodes / 1000) as i32;
            } else {
                prover.forget();
            }
            output.write_all(&said.map(i32::to_le_bytes).concat())?;
            output.flush()?;
            continue;
        }
        if kind == 9 {
            unsafe { set_looks(looks) }
            let (mut numbers, mut counts, mut rows) = (vec![], vec![], vec![]);
            for board in &boards {
                reset();
                if least > 0 {
                    unsafe { harvest::begin(least as i32, bounds) };
                }
                let f = unsafe { best_move(board, &[], 60, number(2) as u32, f64::INFINITY) };
                numbers.extend([f.action, f.score, f.depth, f.nodes as i32].map(i32::to_le_bytes).concat());
                let kept = if least > 0 { packed(unsafe { harvest::end() }) } else { vec![0; 4] };
                counts.extend(&kept[..4]);
                rows.extend(&kept[4..]);
            }
            for part in [numbers, counts, rows] {
                output.write_all(&part)?;
            }
            output.flush()?;
            continue;
        }
        let reaped = kind == 8 && least > 0;
        let kind = if reaped { 4 } else { kind };
        let search = matches!(kind, 0 | 1 | 4);
        if search {
            let all: Vec<u8> = head.iter().copied().chain(boards.iter().flatten().map(|p| *p as u8)).collect();
            unsafe { set_looks(looks) } // first: it may forget
            helpers.ask(&all)?;
        }
        if reaped {
            unsafe { harvest::begin(least as i32, bounds) };
        }
        let said = answer(kind, number(1), number(2) as u32, number(4), &boards[0], &boards[1..]);
        if search {
            helpers.finish();
        }
        output.write_all(&said)?;
        if reaped {
            output.write_all(&packed(unsafe { harvest::end() }))?;
        }
        output.flush()?;
    }
}

fn packed(kept: Vec<harvest::Kept>) -> Vec<u8> {
    let mut said = (kept.len() as i32).to_le_bytes().to_vec();
    for k in kept {
        said.extend(k.board.map(|p| p as u8));
        for x in [k.score, k.depth, k.nodes as i32, k.ply, k.kind] {
            said.extend(x.to_le_bytes());
        }
    }
    said
}

/// A helper searches whatever the first process searches until that has its answer
fn help(which: &str, bits: u32) -> io::Result<()> {
    let requests = cores::become_helper(which, bits)?;
    let mut output = io::stdout().lock();
    output.write_all(&1i32.to_le_bytes())?;
    output.flush()?;
    for bytes in requests {
        let boards: Vec<Board> = bytes[HEAD..].chunks(32).map(|b| std::array::from_fn(|i| b[i] as i8)).collect();
        cores::next_request();
        unsafe {
            if !cores::stop() {
                LOOKS = bytes[0] & LOOK as u8 != 0; // the first process has forgotten what the other kind of search left
                best_move(&boards[0], &boards[1..], 60, u32::MAX, f64::INFINITY);
            }
        }
    }
    Ok(())
}

fn answer(kind: i32, depth: i32, nodes: u32, ms: i32, board: &Board, previous: &[Board]) -> Vec<u8> {
    let bytes = |numbers: &[i32]| numbers.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    unsafe {
        let end = if ms > 0 { now() + ms as f64 } else { f64::INFINITY };
        match kind {
            0 | 4 => {
                let f = best_move(board, previous, depth, nodes, end);
                let mut said = bytes(&[f.action, f.score, f.depth, f.nodes as i32]);
                if kind == 4 {
                    said.extend(BEST.map(|p| p as u8));
                }
                said
            }
            1 => {
                let (outs, _) = style::moves(board);
                let (mut scores, depth) = all_moves(board, &outs, previous, nodes, end);
                if depth == 0 {
                    scores = all_moves(board, &outs, previous, 200_000, f64::INFINITY).0; // as `analyse` in lib.rs
                }
                let mut said = bytes(&[outs.len() as i32]);
                said.extend(bytes(&scores));
                said.extend(outs.iter().flatten().map(|p| *p as u8));
                said
            }
            2 => {
                reset();
                bytes(&[0])
            }
            10 => {
                DRAW = depth.clamp(-1000, 1000);
                bytes(&[0])
            }
            3 => bytes(&[if files::covers(board) { files::lookup6(board) } else if compact::covers(board) { compact::result(Pos::new(board)) } else { table::value(board) }]),
            _ => bytes(&[-1]),
        }
    }
}
