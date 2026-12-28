//! Tricks that can be proven by playing out captures: makhos/play/sacrifice.py, umbrella.py and chains.py.
//! Every result has one entry per move, in the order of `generate`.
//! The answers equal Python's, limits and ties included (engine/finders_check.py). Where a comment says
//! "Python", the order of the loops matters: it decides what is counted and which of two equal lines wins.
use crate::{generate, table, turned, Board, MAX_MOVES, STEP};

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Line {
    pub men_given: i32,
    pub kings_given: i32,
    pub men_won: i32,
    pub kings_won: i32,
    pub deepest: i32,
    pub king_down: bool,
    pub wins: bool,
}

impl Line {
    pub fn net(&self) -> i32 {
        self.men_won - self.men_given + 3 * (self.kings_won - self.kings_given)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Exchange,
    Sacrifice,
    Combination,
    Loss,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sacrifice {
    pub kind: Kind,
    pub line: Line,
}

impl Sacrifice {
    pub fn real(&self) -> bool {
        matches!(self.kind, Kind::Sacrifice | Kind::Combination)
    }
    pub fn beautiful(&self) -> bool {
        self.real() && (self.line.deepest >= 2 || self.line.king_down)
    }
}

/// Umbrella (find, find_grand) and Rom (find_rom; crowned is false there)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trick {
    pub given: i32,
    pub taken: i32,
    pub net: i32,
    pub crowned: bool,
}

// ---------------------------------------------------------------- moves without allocation

/// One stack for the move lists of all depths. A level keeps only as many boards as it has moves.
const ROOM: usize = 1 << 14;
static mut STACK: [Board; ROOM] = [[0; 32]; ROOM];
static mut TOP: usize = 0;
static mut ACTS: [i16; MAX_MOVES] = [0; MAX_MOVES];

/// The moves of one position, on the stack until dropped
struct Moves {
    start: usize,
    n: usize,
}

impl Moves {
    fn of(board: &Board) -> Moves {
        unsafe {
            let start = TOP;
            assert!(start + MAX_MOVES <= ROOM);
            let out = &mut *(STACK.as_mut_ptr().add(start) as *mut [Board; MAX_MOVES]);
            let n = generate(board, out, &mut ACTS);
            TOP = start + n;
            Moves { start, n }
        }
    }
    /// The board after move i, in the mover's view
    fn get(&self, i: usize) -> Board {
        unsafe { STACK[self.start + i] }
    }
}

impl Drop for Moves {
    fn drop(&mut self) {
        unsafe { TOP = self.start }
    }
}

/// Whether the side with this sign (1: the side to move, -1: the other) has a capture
fn can_jump(board: &Board, sign: i8) -> bool {
    for s in 0..32 {
        let piece = board[s] * sign;
        if piece <= 0 {
            continue;
        }
        let dirs = if piece == 2 { 0..4 } else if sign > 0 { 0..2 } else { 2..4 };
        for d in dirs {
            let mut t = STEP[s][d];
            if piece == 2 {
                while t >= 0 && board[t as usize] == 0 {
                    t = STEP[t as usize][d];
                }
            }
            if t < 0 || board[t as usize] * sign >= 0 {
                continue;
            }
            let land = STEP[t as usize][d];
            if land >= 0 && board[land as usize] == 0 {
                return true;
            }
        }
    }
    false
}

pub fn can_capture(board: &Board) -> bool {
    can_jump(board, 1)
}

/// Whether the side to move has a move that is not a capture
fn can_step(board: &Board) -> bool {
    (0..32).any(|s| {
        let piece = board[s];
        piece > 0 && (0..if piece == 1 { 2 } else { 4 }).any(|d| STEP[s][d] >= 0 && board[STEP[s][d] as usize] == 0)
    })
}

/// Pieces of the other side
fn theirs_count(b: &Board) -> i32 {
    b.iter().map(|&x| (x < 0) as i32).sum()
}

fn count(b: &Board, piece: i8) -> i32 {
    b.iter().map(|&x| (x == piece) as i32).sum()
}

fn material(b: &Board) -> i32 {
    count(b, 1) - count(b, -1) + 3 * (count(b, 2) - count(b, -2))
}

// ---------------------------------------------------------------- sacrifice.py

struct TooLong;

struct Solver {
    left: i32,
    my_kings: i32,
    their_kings: i32,
}

/// Python's _rank
fn rank(l: &Line) -> (bool, i32, i32) {
    (l.wins, l.net(), l.deepest)
}

impl Solver {
    fn tally(&self, line: Line, lost: i32, lost_kings: i32, won: i32, won_kings: i32) -> Line {
        let kings_given = (line.kings_given + lost_kings).min(self.my_kings);
        let kings_won = (line.kings_won + won_kings).min(self.their_kings);
        let mut new = Line {
            men_given: line.men_given + line.kings_given + lost - kings_given,
            kings_given,
            men_won: line.men_won + line.kings_won + won - kings_won,
            kings_won,
            ..Line::default()
        };
        new.deepest = line.deepest.max(new.men_given + kings_given - new.men_won - kings_won);
        new.king_down = line.king_down || (kings_given > 0 && new.net() < 0);
        new
    }

    /// Best line for both sides in material; board is seen by the side to move
    fn play(&mut self, board: &Board, mine: bool, line: Line, offers: i32) -> Result<Line, TooLong> {
        self.left = self.left.saturating_sub(1);
        if self.left < 0 {
            return Err(TooLong);
        }
        if !can_capture(board) {
            if mine && offers != 0 {
                let moves = Moves::of(board);
                if moves.n > 0 {
                    return self.offer(&moves, line, offers);
                }
            } else if can_step(board) {
                return Ok(line);
            }
            return Ok(if mine { line } else { Line { wins: true, ..line } });
        }
        let moves = Moves::of(board);
        let (theirs, their_kings) = (theirs_count(board), count(board, -2));
        let mut best: Option<Line> = None;
        for i in 0..moves.n {
            let out = moves.get(i);
            let (n, kings) = (theirs - theirs_count(&out), their_kings - count(&out, -2));
            let next = if mine { self.tally(line, 0, 0, n, kings) } else { self.tally(line, n, kings, 0, 0) };
            let r = self.play(&turned(&out), !mine, next, offers)?;
            if best.map_or(true, |b| if mine { rank(&r) > rank(&b) } else { rank(&r) < rank(&b) }) {
                best = Some(r);
            }
        }
        Ok(best.unwrap_or(line))
    }

    /// Nothing to capture: stop here, or make another move that the opponent must answer by capturing
    fn offer(&mut self, moves: &Moves, line: Line, offers: i32) -> Result<Line, TooLong> {
        let mut best = line;
        for i in 0..moves.n {
            let out = moves.get(i);
            if can_jump(&out, -1) {
                let r = self.play(&turned(&out), false, line, offers - 1)?;
                if rank(&r) > rank(&best) {
                    best = r;
                }
            }
        }
        Ok(best)
    }
}

/// Line after the move that turns `board` into `out` (both seen by the mover), or None if too long
pub fn forced_line(board: &Board, out: &Board, offers: i32, limit: i32) -> Option<Line> {
    let mut solver = Solver { left: limit, my_kings: count(board, 2), their_kings: count(board, -2) };
    let won = theirs_count(board) - theirs_count(out);
    let won_kings = count(board, -2) - count(out, -2);
    let start = solver.tally(Line::default(), 0, 0, won, won_kings);
    solver.play(&turned(out), false, start, offers).ok()
}

/// sacrifice.analyse; Python's defaults are offers 2, limit 3000
pub fn analyse(board: &Board, offers: i32, limit: i32) -> Vec<Option<Sacrifice>> {
    let moves = Moves::of(board);
    let mut lines = [None; MAX_MOVES];
    for i in 0..moves.n {
        lines[i] = forced_line(board, &moves.get(i), 0, limit);
    }
    let safest = lines[..moves.n].iter().flatten().map(Line::net).max().unwrap_or(0);
    (0..moves.n)
        .map(|i| {
            let line = lines[i].filter(|l| l.men_given + l.kings_given != 0)?;
            let out = moves.get(i);
            let mut shot = line;
            if offers != 0 && !line.wins && can_jump(&out, -1) {
                shot = forced_line(board, &out, offers, limit).unwrap_or(line);
            }
            Some(if shot.wins || shot.net() > 0 {
                // won something first and was never down: an exchange
                let kind = if shot.deepest == 0 { Kind::Exchange } else { Kind::Combination };
                Sacrifice { kind, line: shot }
            } else if line.net() < 0 {
                Sacrifice { kind: if line.net() < safest { Kind::Sacrifice } else { Kind::Loss }, line }
            } else {
                Sacrifice { kind: Kind::Exchange, line }
            })
        })
        .collect()
}

// ---------------------------------------------------------------- umbrella.py

const MAX_LINE: i32 = 10; // half-moves of a ทิ้งร่ม
const MAX_PULLS: i32 = 2; // further offers that pull the new king off the edge
const MAX_CAPTURES: i32 = 6; // half-moves of forced captures looked at after the offer
const GRAND: i32 = 3; // pieces taken in one move that make a grand finale

/// The big capture of a shot: (given, taken, crowned)
type Big = Option<(i32, i32, bool)>;

/// (net material for us, big capture) with the best captures of both sides; board is seen by the side to move
fn follow(board: &Board, mine: bool, given: i32, big: Big, left: i32) -> (i32, Big) {
    let here = material(board) * if mine { 1 } else { -1 };
    let capture = can_capture(board);
    if !capture && !can_step(board) {
        return (here + if mine { -100 } else { 100 }, big);
    }
    if !capture || left == 0 {
        return (here, big);
    }
    let moves = Moves::of(board);
    let (theirs, kings) = (theirs_count(board), count(board, 2));
    let mut best: Option<(i32, Big)> = None;
    for i in 0..moves.n {
        let out = moves.get(i);
        let n = theirs - theirs_count(&out);
        let mut now = big;
        if mine && n >= 2 && given != 0 && big.map_or(true, |b| n > b.1) {
            now = Some((given, n, count(&out, 2) > kings));
        }
        let r = follow(&turned(&out), !mine, given + if mine { 0 } else { n }, now, left - 1);
        let key = |x: &(i32, Big)| (x.0, x.1.is_some());
        if best.map_or(true, |b| if mine { key(&r) > key(&b) } else { key(&r) < key(&b) }) {
            best = Some(r);
        }
    }
    best.unwrap_or((here, big))
}

/// What the move to `out` costs by itself: nothing, or the two men a new king is worth more than a man
fn crowned_by_move(board: &Board, out: &Board) -> i32 {
    if count(out, 2) > count(board, 2) { 2 } else { 0 }
}

pub fn find(board: &Board) -> Vec<Option<Trick>> {
    let moves = Moves::of(board);
    if can_capture(board) {
        return vec![None; moves.n];
    }
    let start = material(board);
    (0..moves.n)
        .map(|i| {
            let out = moves.get(i);
            if !can_jump(&out, -1) {
                return None;
            }
            let (net, big) = follow(&turned(&out), false, 0, None, MAX_CAPTURES);
            let (given, taken, crowned) = big?;
            (net - start - crowned_by_move(board, &out) > 0).then_some(Trick { given, taken, net: net - start, crowned })
        })
        .collect()
}

/// (material for us, given, taken, caught)
type Caught = (i32, i32, i32, bool);

/// The best captures of both sides; board is seen by the side to move.
/// king: square, in our view, of a king the opponent got by capturing in this line, or -1.
fn rom(board: &Board, mine: bool, given: i32, taken: i32, king: i32, caught: bool, left: i32, offers: i32) -> Caught {
    let here = material(board) * if mine { 1 } else { -1 };
    let capture = can_capture(board);
    if !capture && !can_step(board) {
        return (here + if mine { -100 } else { 100 }, given, taken, caught);
    }
    let key = |x: &Caught| (x.0, x.3);
    if !capture && mine && king >= 0 && offers != 0 && left != 0 {
        // a new king stands on the edge, where it cannot be jumped: only another offer pulls it out
        let moves = Moves::of(board);
        let mut best = (here, given, taken, caught);
        for i in 0..moves.n {
            let out = moves.get(i);
            if can_jump(&out, -1) {
                let r = rom(&turned(&out), false, given, taken, king, caught, left - 1, offers - 1);
                if key(&r) > key(&best) {
                    best = r;
                }
            }
        }
        return best;
    }
    if !capture || left == 0 {
        return (here, given, taken, caught);
    }
    let moves = Moves::of(board);
    let (theirs, kings) = (theirs_count(board), count(board, 2));
    let mut best: Option<Caught> = None;
    for i in 0..moves.n {
        let out = moves.get(i);
        let n = theirs - theirs_count(&out);
        let (mut now, mut hit) = (king, caught);
        let r = if mine {
            if king >= 0 && out[king as usize] == 0 {
                // the king is gone from its square: taken
                (now, hit) = (-1, true);
            }
            rom(&turned(&out), false, given, taken + n, now, hit, left - 1, offers)
        } else {
            // that king itself captured and moved on, or a man became a king
            if (king >= 0 && out[(31 - king) as usize] != 2) || count(&out, 2) > kings {
                // Python raises IndexError where no new king square exists; here the king is forgotten
                now = (0..32).find(|&s| out[s] == 2 && board[s] != 2).map_or(-1, |s| 31 - s as i32);
            }
            rom(&turned(&out), true, given + n, taken, now, hit, left - 1, offers)
        };
        if best.map_or(true, |b| if mine { key(&r) > key(&b) } else { key(&r) < key(&b) }) {
            best = Some(r);
        }
    }
    best.unwrap_or((here, given, taken, caught))
}

pub fn find_rom(board: &Board) -> Vec<Option<Trick>> {
    let moves = Moves::of(board);
    if can_capture(board) {
        return vec![None; moves.n];
    }
    let start = material(board);
    (0..moves.n)
        .map(|i| {
            let out = moves.get(i);
            if !can_jump(&out, -1) {
                return None;
            }
            let (net, given, taken, caught) = rom(&turned(&out), false, 0, 0, -1, false, MAX_LINE, MAX_PULLS);
            (caught && net - start - crowned_by_move(board, &out) >= 0)
                .then_some(Trick { given, taken, net: net - start, crowned: false })
        })
        .collect()
}

/// (pieces taken in one move, pieces given before it) that we can force. `left` counts positions; once it is
/// below 0 the answer for this first move is thrown away, so the loops may stop.
fn grand_ours(b: &Board, offers: i32, given: i32, left: &mut i32) -> (i32, i32) {
    *left = left.saturating_sub(1);
    if *left < 0 {
        return (0, 0);
    }
    let capture = can_capture(b);
    if !capture && offers == 0 {
        return (0, 0);
    }
    let moves = Moves::of(b);
    let theirs = theirs_count(b);
    let mut best = (0, 0);
    if capture {
        let most = (0..moves.n).map(|i| theirs - theirs_count(&moves.get(i))).max().unwrap_or(0);
        best = (most, given);
    }
    for i in 0..moves.n {
        let out = moves.get(i);
        if can_jump(&out, -1) {
            best = best.max(grand_theirs(&turned(&out), offers - !capture as i32, given, left));
            if *left < 0 {
                break;
            }
        }
    }
    best
}

/// b is a board on which the opponent has to capture
fn grand_theirs(b: &Board, offers: i32, given: i32, left: &mut i32) -> (i32, i32) {
    let moves = Moves::of(b);
    let theirs = theirs_count(b);
    let mut best: Option<(i32, i32)> = None;
    for i in 0..moves.n {
        let out = moves.get(i);
        let r = grand_ours(&turned(&out), offers, given + theirs - theirs_count(&out), left);
        best = Some(best.map_or(r, |b| b.min(r)));
        if *left < 0 {
            break;
        }
    }
    best.unwrap_or((0, 0))
}

/// Python's defaults are offers 4, limit 6000
pub fn find_grand(board: &Board, offers: i32, limit: i32) -> Vec<Option<Trick>> {
    let moves = Moves::of(board);
    if moves.n < 2 || can_capture(board) {
        return vec![None; moves.n];
    }
    (0..moves.n)
        .map(|i| {
            let out = moves.get(i);
            if !can_jump(&out, -1) {
                return None;
            }
            let mut left = limit.div_euclid(2);
            let (taken, given) = grand_theirs(&turned(&out), offers - 1, 0, &mut left);
            (taken >= GRAND && left >= 0 && taken > given)
                .then_some(Trick { given, taken, net: taken - given, crowned: false })
        })
        .collect()
}

// ---------------------------------------------------------------- chains.py

/// Pieces we give at least, on the way to a proven win, against every defence; -1 if there is no such chain.
/// board is seen by the side to move; left: positions left.
fn solve(board: &Board, mine: bool, offers: i32, given: i32, left: &mut i32) -> i32 {
    *left = left.saturating_sub(1);
    if *left < 0 {
        return -1;
    }
    let pieces: i32 = board.iter().map(|&x| (x != 0) as i32).sum();
    let capture = can_capture(board);
    if !capture && !can_step(board) {
        return if mine { -1 } else { given };
    }
    let mut best = -1;
    if pieces <= 5 {
        let v = table::value(board);
        if mine {
            if v <= 0 {
                return -1;
            }
            best = given;
        } else {
            if v >= 0 {
                return -1;
            }
            if !capture {
                return given;
            }
        }
    }
    if mine {
        if !capture && offers == 0 {
            return best;
        }
        let moves = Moves::of(board);
        for k in 0..moves.n {
            let out = moves.get(k);
            if !capture && !can_jump(&out, -1) {
                continue;
            }
            let r = solve(&turned(&out), false, offers - !capture as i32, given, left);
            best = best.max(r);
            if *left < 0 {
                break;
            }
        }
        return best;
    }
    if !capture {
        return -1; // the opponent has a free move and the result is not known
    }
    let moves = Moves::of(board);
    let mut worst = 99;
    for k in 0..moves.n {
        let out = moves.get(k);
        let lost = pieces - out.iter().map(|&x| (x != 0) as i32).sum::<i32>();
        let r = solve(&turned(&out), true, offers, given + lost, left);
        if r < 0 {
            return -1;
        }
        worst = worst.min(r);
    }
    worst
}

/// chains.find_chains with all its arguments
pub fn find_chains_with(board: &Board, least: i32, offers: i32, limit: i32) -> Vec<Option<i32>> {
    let moves = Moves::of(board);
    if !table::ready() || moves.n < 2 || can_capture(board) {
        return vec![None; moves.n];
    }
    (0..moves.n)
        .map(|i| {
            let out = moves.get(i);
            if !can_jump(&out, -1) {
                return None;
            }
            let mut left = limit.div_euclid(4);
            let given = solve(&turned(&out), false, offers - 1, 0, &mut left);
            (given >= least && left >= 0).then_some(given)
        })
        .collect()
}

/// chains.find_chains with its defaults: pieces given at least (Chain.given), needs the endgame table
pub fn find_chains(board: &Board) -> Vec<Option<i32>> {
    find_chains_with(board, 2, 6, 200000)
}

// ---------------------------------------------------------------- for finders_check.mjs

const FIELDS: usize = 10;
/// [moves, then FIELDS numbers per move: whether there is an entry, and its fields]
static mut REPORT: [i32; 1 + MAX_MOVES * FIELDS] = [0; 1 + MAX_MOVES * FIELDS];

#[no_mangle]
pub extern "C" fn finders_report_ptr() -> *const u8 {
    core::ptr::addr_of!(REPORT) as *const u8
}

unsafe fn report<T>(found: Vec<Option<T>>, fields: impl Fn(T) -> [i32; FIELDS - 1]) {
    REPORT[0] = found.len() as i32;
    for (i, entry) in found.into_iter().enumerate() {
        let row = &mut REPORT[1 + i * FIELDS..1 + (i + 1) * FIELDS];
        row.fill(0);
        if let Some(x) = entry {
            row[0] = 1;
            row[1..].copy_from_slice(&fields(x));
        }
    }
}

fn line_fields(kind: i32, l: Line) -> [i32; FIELDS - 1] {
    [kind, l.men_given, l.kings_given, l.men_won, l.kings_won, l.deepest, l.king_down as i32, l.wins as i32, 0]
}

fn trick_fields(t: Trick) -> [i32; FIELDS - 1] {
    [t.given, t.taken, t.net, t.crowned as i32, 0, 0, 0, 0, 0]
}

/// One finder on the board at board_ptr
#[no_mangle]
pub extern "C" fn finders_run(which: i32, offers: i32, limit: i32, least: i32) {
    unsafe {
        let board = crate::BOARD;
        match which {
            0 => report(vec![can_capture(&board).then_some(())], |_| [0; FIELDS - 1]),
            1 => report(analyse(&board, offers, limit), |s| line_fields(s.kind as i32, s.line)),
            2 => {
                let moves = Moves::of(&board);
                let lines = (0..moves.n).map(|i| forced_line(&board, &moves.get(i), offers, limit)).collect();
                report(lines, |l| line_fields(0, l))
            }
            3 => report(find(&board), trick_fields),
            4 => report(find_rom(&board), trick_fields),
            5 => report(find_grand(&board, offers, limit), trick_fields),
            _ => report(find_chains_with(&board, least, offers, limit), |g| [g, 0, 0, 0, 0, 0, 0, 0, 0]),
        }
    }
}
