//! How long nothing has happened, for endings with 6 pieces: the game is drawn after 50 plies without a capture or a man's move.
use crate::table::Pos;
use crate::Board;

pub(crate) const PLIES: i32 = 50;

static mut ROOT: Pos = Pos { me: 0, opp: 0, kings: 0 };
static mut CLOCK: i32 = 0; // plies since the last capture or man's move before ROOT

/// Same men and as many pieces: only kings have moved in between, for neither men nor captures can be taken back
pub(crate) fn same_phase(a: Pos, b: Pos) -> bool {
    a.pieces() == b.pieces() && a.me & !a.kings == b.me & !b.kings && a.opp & !a.kings == b.opp & !b.kings
}

/// Before a search from `board`. The earlier boards tell how long nothing has happened; their order does not matter
pub(crate) fn begin(board: &Board, previous: &[Board]) {
    unsafe {
        ROOT = Pos::new(board);
        let quiet = |b: &&Board| {
            let p = Pos::new(b);
            same_phase(p, ROOT) || same_phase(p.turned(), ROOT)
        };
        CLOCK = previous.iter().filter(quiet).count() as i32;
    }
}

/// Such plies up to a position of the search `ply` moves from the root
pub(crate) fn at(p: Pos, ply: i32) -> i32 {
    let seen = if ply % 2 == 0 { p } else { p.turned() };
    unsafe { if same_phase(seen, ROOT) { CLOCK + ply } else { 0 } }
}
