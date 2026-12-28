//! What a search learned on its way: positions inside its tree, with the score it gave them. For training data only.
//!
//! Off by default. The search only tells `keep` what it has just worked out and never reads anything back, so moves, scores
//! and the number of positions stay the same (tests/test_harvest.py).
//! Kept are quiet positions with a choice of moves, as in the training games, each once: with its deepest score.
use crate::Board;
use std::collections::HashMap;

/// How a score is known
pub(crate) const EXACT: i32 = 1;

pub(crate) struct Kept {
    pub board: Board,
    pub score: i32, // a win or loss counts from the root of the search
    pub depth: i32,
    pub nodes: u32, // positions visited below it, this time
    pub ply: i32,
    pub kind: i32, // 1 exact, -1 the score is at least this, 0 at most this
}

static mut ON: bool = false;
static mut LEAST_DEPTH: i32 = 0;
static mut BOUNDS: bool = false;
static mut KEPT: Option<HashMap<i64, Kept>> = None;

/// From now on; `bounds`: also positions of which only a limit is known
pub(crate) unsafe fn begin(least_depth: i32, bounds: bool) {
    (ON, LEAST_DEPTH, BOUNDS) = (true, least_depth, bounds);
    KEPT = Some(HashMap::new());
}

/// The harvest since `begin`, in a fixed order; and stop
pub(crate) unsafe fn end() -> Vec<Kept> {
    ON = false;
    let mut all: Vec<_> = KEPT.take().unwrap_or_default().into_iter().collect();
    all.sort_by_key(|(key, _)| *key);
    all.into_iter().map(|(_, k)| k).collect()
}

#[inline(always)]
pub(crate) unsafe fn keep(board: &Board, key: i64, score: i32, depth: i32, nodes: u32, ply: usize, kind: i32) {
    if ON && depth >= LEAST_DEPTH && (kind == EXACT || BOUNDS) {
        add(board, key, score, depth, nodes, ply, kind);
    }
}

#[cold]
unsafe fn add(board: &Board, key: i64, score: i32, depth: i32, nodes: u32, ply: usize, kind: i32) {
    let Some(all) = KEPT.as_mut() else { return };
    let better = |old: &Kept| (kind == EXACT, depth) >= (old.kind == EXACT, old.depth);
    if all.get(&key).map_or(true, better) {
        all.insert(key, Kept { board: *board, score, depth, nodes, ply: ply as i32, kind });
    }
}
