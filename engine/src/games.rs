//! Training games inside the program: `play` of makhos/learn/fast.mjs without node and without a pipe between them. The same seed makes
//! the same games, so both can be compared (tests/test_games.py).
//!
//!     makhos net.bin tablebase_5.npy [6 pieces] --games=OUT --nodes=5000 --seconds=900 --seed=1 [--count=N] [--blunder=0.05] [--starts=FILE] [--look]
//!
//! starts: boards of 32 bytes to begin from; without it each game begins with 2 to 10 random half-moves. count: stop after so many games.
//! Writes OUT.boards, 32 bytes for every quiet position, and OUT.numbers, int32 x 8 for each, as fast.mjs: score, result for its side,
//! number of the game, half-moves since its start, move, depth, nodes, 0 (which network).
use crate::{best_move, generate, reset, table, turned, Board, BEST, MAX_MOVES, MAX_PREVIOUS};
use std::io;
use std::time::{Duration, Instant};

pub(crate) struct Job {
    pub out: String,
    pub nodes: u32,
    pub seconds: f64,
    pub count: usize,
    pub seed: u32,
    pub blunder: f64, // how often a random move is played instead of the best
    pub starts: Vec<Board>,
}

/// mulberry32, as in fast.mjs
struct Chance(u32);

impl Chance {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        (t ^ (t >> 14)) as f64 / 4294967296.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }
}

struct Moves {
    outs: Box<[Board; MAX_MOVES]>,
    acts: [i16; MAX_MOVES],
}

impl Moves {
    fn of(&mut self, board: &Board) -> &[Board] {
        let n = generate(board, &mut self.outs, &mut self.acts);
        &self.outs[..n]
    }
}

fn pieces(board: &Board) -> usize {
    board.iter().filter(|x| **x != 0).count()
}

fn opening(least: usize, most: usize, chance: &mut Chance, moves: &mut Moves) -> Board {
    'again: loop {
        let mut board: Board = std::array::from_fn(|i| if i < 8 { -1 } else if i > 23 { 1 } else { 0 });
        for _ in 0..least + chance.below(most - least + 1) {
            let outs = moves.of(&board);
            if outs.is_empty() {
                continue 'again;
            }
            board = turned(&outs[chance.below(outs.len())]);
        }
        return board;
    }
}

/// A quiet position: the board, its score, the half-move, and of the search: move, depth, nodes
type Kept = (Board, i32, usize, [i32; 3]);

/// The result for the side that begins, or None if the game was not finished
fn play(mut board: Board, job: &Job, chance: &mut Chance, moves: &mut Moves, keep: &mut Vec<Kept>) -> Option<i32> {
    reset();
    let mut past: Vec<Board> = Vec::new();
    let mut clock = 0;
    for ply in 0..200 {
        let (sign, count) = (if ply % 2 == 1 { -1 } else { 1 }, pieces(&board));
        if !board.iter().any(|x| *x > 0) {
            return Some(-sign);
        }
        if count <= 5 {
            return Some(sign * table::value(&board).signum());
        }
        let repeats = (0..ply).rev().skip(1).step_by(2).filter(|i| past[*i] == board).count();
        if repeats >= 2 || clock >= 50 {
            return Some(0);
        }
        let outs = moves.of(&board);
        if outs.is_empty() {
            return Some(-sign);
        }
        let mut next = outs[0];
        if outs.len() > 1 {
            let previous = &past[past.len().saturating_sub(MAX_PREVIOUS)..];
            let (found, best) = unsafe { (best_move(&board, previous, 60, job.nodes, f64::INFINITY), BEST) };
            if found.depth > 0 && pieces(&outs[0]) == count {
                keep.push((board, found.score, ply, [found.action, found.depth, found.nodes as i32]));
            }
            next = if job.blunder > 0.0 && chance.next() < job.blunder { outs[chance.below(outs.len())] } else { best };
            if found.depth == 0 && next == [0; 32] {
                next = outs[0];
            }
        }
        clock += 1;
        if (0..32).any(|i| (board[i] == 1 || board[i] < 0) && next[i] == 0) {
            clock = 0;
        }
        past.push(board);
        board = turned(&next);
    }
    None
}

/// Plays until the time is over; returns games and positions
pub(crate) fn run(job: &Job) -> io::Result<(usize, usize)> {
    let end = Instant::now() + Duration::from_secs_f64(job.seconds);
    let (mut chance, mut moves) = (Chance(job.seed), Moves { outs: Box::new([[0; 32]; MAX_MOVES]), acts: [0; MAX_MOVES] });
    let (mut boards, mut numbers, mut games) = (Vec::<u8>::new(), Vec::<u8>::new(), 0);
    while Instant::now() < end && games < job.count {
        let start = if job.starts.is_empty() { opening(2, 10, &mut chance, &mut moves) } else { job.starts[chance.below(job.starts.len())] };
        let mut keep = Vec::new();
        let Some(result) = play(start, job, &mut chance, &mut moves, &mut keep) else { continue };
        if keep.is_empty() {
            continue;
        }
        for (board, score, ply, [action, depth, nodes]) in &keep {
            boards.extend(board.map(|x| x as u8));
            for x in [(*score).clamp(-15000, 15000), if ply % 2 == 1 { -result } else { result }, games as i32, *ply as i32, *action, *depth, *nodes, 0] {
                numbers.extend(x.to_le_bytes());
            }
        }
        games += 1;
    }
    std::fs::write(format!("{}.boards", job.out), &boards)?;
    std::fs::write(format!("{}.numbers", job.out), &numbers)?;
    Ok((games, boards.len() / 32))
}
