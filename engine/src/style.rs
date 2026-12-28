//! How Trickster (and Master) choose a move: `choose` of makhos/play/styles.py, with the same limits and order of thoughts.
//! Scores are in hundredths of a man for the side to move. Indices are those of the moves from `generate`.
use crate::finders::{self, Kind, Sacrifice, Trick};
use crate::{all_moves, best_move, cool, generate, hash, now, reset, table, turned, Board, DECIDED, MAX_MOVES, WIN};

const EXACT: usize = 5; // pieces from which the endgame table knows everything
const MAX_WIN_PLIES: i32 = 48; // a sacrifice may slow a proven win down to this
const OPENING_PIECES: usize = 14; // moves are varied while at least this many pieces are left
const MAX_CHECKS: usize = 3;
const LONG_CHAIN: i32 = 3;
const LEVEL: f64 = 0.55;
const AHEAD: f64 = 0.80;
const STEER_MIN_NODES: u32 = 50000;
const STEER_MOVES: usize = 6;
const COOL_GAIN: f64 = 0.4;
const COOL_TURNS: i32 = 3;
const REPEATS_FROM: usize = 3; // earlier positions from which one can come back
const VARIETY: i32 = 5;
const FIRST_SHARE: f64 = 0.35; // of the time for finding the best move; the rest is for checking tricks

// Trickster's limits, in win chances
const MAX_DROP: f64 = 0.40;
const LEVEL_DROP: f64 = 0.06;
const MIN_CHANCE: f64 = 0.42;
const STEER: f64 = 0.05;
const STEER_MARGIN: i32 = 8;
const SEN: i32 = 3;

#[derive(Clone, Copy, PartialEq)]
pub enum Reason {
    OnlyMove,
    Strongest,
    Variety,
    Steering,
    Trap,
    Umbrella,
    Shot,
    Sacrifice,
    Combination,
    Sen,
}

pub struct Decision {
    pub index: usize,
    pub after: Board,
    pub score: i32,
    pub depth: i32,
    pub reason: Reason,
    pub drop: i32,
}

/// A shot, a grand finale, or a chain of sacrifices that the endgame table proves
#[derive(Clone, Copy)]
enum Shot {
    Seen(Trick),
    Chain(i32),
}

impl Shot {
    fn size(&self) -> f64 {
        match self {
            Shot::Seen(t) => t.taken as f64 + t.crowned as i32 as f64 + t.given as f64 / 2.0,
            Shot::Chain(given) => *given as f64 + 1.5,
        }
    }
    fn proven(&self) -> bool {
        matches!(self, Shot::Chain(_))
    }
}

pub(crate) fn moves(board: &Board) -> (Vec<Board>, Vec<i16>) {
    let (mut out, mut act) = ([[0; 32]; MAX_MOVES], [0; MAX_MOVES]);
    let n = generate(board, &mut out, &mut act);
    (out[..n].to_vec(), act[..n].to_vec())
}

fn pieces(board: &Board) -> usize {
    board.iter().filter(|p| **p != 0).count()
}

fn theirs(board: &Board) -> usize {
    board.iter().filter(|p| **p < 0).count()
}

fn win_chance(score: i32) -> f64 {
    if score.abs() > DECIDED {
        return (score > 0) as i32 as f64;
    }
    1.0 / (1.0 + (-score as f64 / 40.0).exp())
}

fn allowed(score: i32, best: i32) -> bool {
    if score >= best {
        return true;
    }
    if best > DECIDED {
        return score >= WIN - MAX_WIN_PLIES; // a slower win is still a win
    }
    if score < -DECIDED {
        return false;
    }
    let (chance, top) = (win_chance(score), win_chance(best));
    let ahead = ((top - LEVEL) / (AHEAD - LEVEL)).clamp(0.0, 1.0);
    top - chance <= LEVEL_DROP + ahead * (MAX_DROP - LEVEL_DROP) && chance >= MIN_CHANCE
}

fn may_steer(score: i32, best: i32) -> bool {
    if best.abs() > DECIDED || score.abs() > DECIDED {
        return score >= best;
    }
    let chance = win_chance(best);
    chance - win_chance(score) <= STEER && (chance >= AHEAD || best - score <= STEER_MARGIN)
}

struct Rng(u32);

impl Rng {
    /// Below n; always 0 with seed 0
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as usize % n
    }
}

/// The position to move in, and everything the searches of this turn share
struct Turn<'a> {
    board: &'a Board,
    outs: Vec<Board>,
    acts: Vec<i16>,
    previous: &'a [Board],
    quiet: i32,
    nodes: u32,
    end: f64,
}

impl Turn<'_> {
    /// styles._score_all: at least depth 1, whatever the limits say
    unsafe fn score_all(&self) -> (Vec<i32>, i32) {
        let (mut nodes, mut end) = (self.nodes, self.end);
        loop {
            let (scores, depth) = all_moves(self.board, &self.outs, self.previous, nodes, end);
            if depth > 0 {
                return (scores, depth);
            }
            nodes = if now() >= end { 200_000 } else { nodes.saturating_mul(10).max(20000) }; // late already: one short look
            end = f64::INFINITY;
        }
    }

    /// styles._check: score of a move, searched as deep as the best move was; None if it could not be
    unsafe fn check(&self, i: usize, depth: i32) -> Option<i32> {
        let next = turned(&self.outs[i]);
        let mut past = vec![];
        if self.board[self.acts[i] as usize / 32] == 2 && theirs(&self.outs[i]) == theirs(self.board) {
            past.extend_from_slice(self.previous);
            past.push(*self.board);
            let seen = past.iter().rev().skip(1).step_by(2).filter(|b| **b == next).count();
            if self.quiet + 1 >= 50 || seen >= 2 {
                return Some(0);
            }
        }
        let f = best_move(&next, &past, (depth - 1).max(1), self.nodes.saturating_mul(2), self.end);
        if f.depth == 0 || (f.score.abs() <= DECIDED && f.depth < depth - 2) {
            return None;
        }
        Some(-f.score)
    }

    /// sen.is_sen: a sacrifice that takes nothing back, and is sound
    unsafe fn is_sen(&self, i: usize) -> bool {
        let out = &self.outs[i];
        if theirs(out) < theirs(self.board) || !finders::can_capture(&turned(out)) {
            return false;
        }
        match finders::forced_line(self.board, out, 0, 3000) {
            Some(line) if line.net() < 0 => {}
            _ => return false,
        }
        if self.outs.iter().all(|o| finders::forced_line(self.board, o, 0, 3000).is_some_and(|l| l.net() < 0)) {
            return false; // something was lost whatever we played
        }
        let mut now = turned(out);
        let first = best_move(&now, &[], 60, 6000, self.end);
        if first.depth == 0 || -first.score < -20 {
            return false;
        }
        let worth = |b: &Board| b.iter().map(|p| match p { -1 => 1, -2 => 3, _ => 0 }).sum::<i32>();
        let (mut given, mut taken, mut ours) = (0, 0, false);
        for _ in 0..8 {
            let (outs, acts) = moves(&now);
            if outs.is_empty() {
                break;
            }
            let mut k = 0;
            if outs.len() > 1 {
                let action = best_move(&now, &[], 60, 3000, self.end).action;
                match acts.iter().position(|a| *a as i32 == action) {
                    Some(x) => k = x,
                    None => return false, // out of time
                }
            }
            let lost = worth(&now) - worth(&outs[k]);
            if ours {
                taken += lost;
            } else {
                given += lost;
            }
            now = turned(&outs[k]);
            ours = !ours;
            if given > 0 && taken >= given {
                return false;
            }
        }
        given > taken
    }
}

fn first_max<T: PartialOrd + Copy>(items: impl Iterator<Item = (usize, T)>) -> Option<usize> {
    let mut best: Option<(usize, T)> = None;
    for (i, v) in items {
        if best.map_or(true, |b| v > b.1) {
            best = Some((i, v));
        }
    }
    best.map(|b| b.0)
}

/// How spectacular a move is: any umbrella and any long winning chain first, then the size of the sacrifice or shot
fn size(sac: &Option<Sacrifice>, rom: &Option<Trick>, shot: &Option<Shot>) -> (f64, f64) {
    let given = sac.map_or(0, |s| s.line.king_down as i32 * 2 + s.line.deepest) as f64;
    let long = match shot {
        Some(Shot::Chain(n)) if *n >= LONG_CHAIN => shot.unwrap().size(),
        _ => 0.0,
    };
    (rom.map_or(0.0, |r| r.taken as f64 + r.given as f64 / 2.0).max(long), given.max(shot.map_or(0.0, |s| s.size())))
}

fn kind_reason(sac: &Option<Sacrifice>) -> Reason {
    match sac {
        Some(s) if s.kind == Kind::Combination => Reason::Combination,
        _ => Reason::Sacrifice,
    }
}

pub unsafe fn choose(board: &Board, previous: &[Board], quiet: i32, trickster: bool, nodes: u32, ms: f64, keep: bool, seed: u32) -> Decision {
    let start = now();
    let (outs, acts) = moves(board);
    let decide = |i: usize, reason, score: i32, depth, best: i32| Decision {
        index: i, after: outs[i], score, depth, reason, drop: (best - score).max(0),
    };
    if outs.len() == 1 {
        return decide(0, Reason::OnlyMove, 0, 0, 0);
    }
    let count = outs.len();
    let mut rng = Rng(seed);
    if !keep || previous.len() >= REPEATS_FROM {
        reset(); // stored scores do not know which positions have already occurred
    }
    let mut turn = Turn { board, outs: outs.clone(), acts, previous, quiet, nodes, end: start + ms };

    // styles._strongest
    let f = best_move(board, previous, 60, nodes, start + ms * FIRST_SHARE);
    let same: Vec<usize> = (0..count).filter(|i| turn.acts[*i] as i32 == f.action).collect();
    if f.stopped && f.nodes < nodes {
        turn.nodes = f.nodes.max(1000); // time ran out first: the checks get as much as this search did
    }
    let (best, best_score, depth) = if f.depth > 0 && same.len() == 1 {
        (same[0], f.score, f.depth)
    } else {
        let (scores, reached) = turn.score_all();
        let i = first_max(scores.iter().copied().enumerate()).unwrap();
        (i, scores[i], reached)
    };

    let sacrifices = finders::analyse(board, 2, 3000);
    let (mut roms, mut shots) = (vec![None; count], vec![None; count]);
    if trickster {
        fn put<T: Copy, U>(into: &mut [Option<U>], from: Vec<Option<T>>, make: impl Fn(T) -> U) {
            for (i, t) in from.into_iter().enumerate() {
                if let Some(t) = t {
                    into[i] = Some(make(t));
                }
            }
        }
        put(&mut roms, finders::find_rom(board), |t| t);
        put(&mut shots, finders::find(board), Shot::Seen);
        put(&mut shots, finders::find_grand(board, 4, 6000), Shot::Seen);
        if table::ready() {
            for (i, given) in finders::find_chains(board).into_iter().enumerate() {
                if let Some(chain) = given.map(Shot::Chain) {
                    if shots[i].map_or(true, |s| s.size() < chain.size()) {
                        shots[i] = Some(chain);
                    }
                }
            }
        }
    }
    let size_of = |i: usize| size(&sacrifices[i], &roms[i], &shots[i]);
    let named = |i: usize| if roms[i].is_some() { Reason::Umbrella } else if shots[i].is_some() { Reason::Shot } else { kind_reason(&sacrifices[i]) };

    if pieces(board) <= EXACT && table::ready() {
        let offers: Vec<bool> = (0..count).map(|i| roms[i].is_some() || shots[i].is_some() || sacrifices[i].is_some_and(|s| s.real())).collect();
        return match exact(&turn, trickster, &offers, size_of, &mut rng) {
            Some((i, reason, score)) => decide(i, reason.unwrap_or_else(|| named(i)), score, depth, best_score),
            None => decide(best, Reason::Strongest, best_score, depth, best_score),
        };
    }

    let mut scores: Option<Vec<i32>> = None;
    if trickster && best_score >= -DECIDED && pieces(board) > EXACT {
        let big = |i: &usize| roms[*i].is_some() || shots[*i].is_some() || sacrifices[*i].is_some_and(|s| s.beautiful());
        let small = |i: &usize| !big(i) && sacrifices[*i].is_some_and(|s| s.kind == Kind::Sacrifice);
        let mut liked: Vec<usize> = (0..count).filter(big).chain((0..count).filter(small)).collect();
        if !liked.is_empty() {
            let all = turn.score_all().0;
            // this look is less deep, so it only sorts out the moves worth a proper check
            let top = *all.iter().max().unwrap();
            liked.retain(|i| *i == best || shots[*i].is_some_and(|s| s.proven()) || allowed(all[*i], top));
            liked.sort_by(|a, b| (size_of(*b), all[*b]).partial_cmp(&(size_of(*a), all[*a])).unwrap());
            scores = Some(all);
        }
        for &i in liked.iter().take(MAX_CHECKS) {
            let mut score = Some(best_score);
            if i != best {
                score = turn.check(i, depth);
                if shots[i].is_some_and(|s| s.proven()) {
                    score = Some(score.unwrap_or(0).max(WIN - MAX_WIN_PLIES)); // the search may not see the end of a long chain
                }
            }
            let Some(score) = score.filter(|s| i == best || allowed(*s, best_score)) else { continue };
            let mut sen = roms[i].is_none() && shots[i].is_none() && sacrifices[i].is_some_and(|s| s.kind == Kind::Sacrifice);
            if sen && (best_score - score > SEN || !turn.is_sen(i)) {
                if !sacrifices[i].unwrap().beautiful() {
                    continue;
                }
                sen = false;
            }
            return decide(i, if sen { Reason::Sen } else { named(i) }, score, depth, best_score);
        }
    }

    if trickster && nodes >= STEER_MIN_NODES && best_score.abs() <= DECIDED && pieces(board) > EXACT + 1 {
        let all = scores.get_or_insert_with(|| turn.score_all().0);
        let i = steer(&outs, all, best);
        if i != best {
            if let Some(score) = turn.check(i, depth).filter(|s| may_steer(*s, best_score)) {
                return decide(i, Reason::Steering, score, depth, best_score);
            }
        }
    }

    if pieces(board) >= OPENING_PIECES && best_score.abs() <= DECIDED {
        // near-equal opening moves, so that a lost game cannot simply be replayed
        let all = scores.get_or_insert_with(|| turn.score_all().0);
        let top = *all.iter().max().unwrap();
        let mut near: Vec<usize> = (0..count).filter(|i| *i != best && all[*i] >= top - VARIETY).collect();
        if seed != 0 {
            for k in (1..near.len()).rev() {
                near.swap(k, rng.below(k + 1));
            }
        }
        let mut choices = vec![(best, best_score)];
        for &i in near.iter().take(MAX_CHECKS - 1) {
            if let Some(score) = turn.check(i, depth).filter(|s| *s >= best_score - VARIETY) {
                choices.push((i, score));
            }
        }
        let (i, score) = choices[rng.below(choices.len())];
        return decide(i, if i == best { Reason::Strongest } else { Reason::Variety }, score, depth, best_score);
    }
    decide(best, Reason::Strongest, best_score, depth, best_score)
}

/// styles._steer: the move close to the best after which the most beauty can be expected
fn steer(outs: &[Board], scores: &[i32], best: usize) -> usize {
    let top = *scores.iter().max().unwrap();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by_key(|i| -scores[*i]);
    let mut near = vec![best];
    near.extend(order.into_iter().filter(|i| *i != best && may_steer(scores[*i], top)).take(STEER_MOVES - 1));
    if near.len() == 1 {
        return best;
    }
    let beauty = cool::expected(&near.iter().map(|i| outs[*i]).collect::<Vec<_>>(), COOL_TURNS);
    let k = first_max((0..near.len()).map(|k| (k, (beauty[k], scores[near[k]])))).unwrap();
    if beauty[k] >= beauty[0] + COOL_GAIN { near[k] } else { best }
}

/// styles._exact: fun where every result is known. None: play the engine's move; no reason: whatever trick the move is.
unsafe fn exact(turn: &Turn, trickster: bool, offers: &[bool], size_of: impl Fn(usize) -> (f64, f64), rng: &mut Rng) -> Option<(usize, Option<Reason>, i32)> {
    let values: Vec<i32> = turn.outs.iter().map(table::child_value).collect(); // for the opponent: < 0 lost in -v - 1 plies, 0 drawn
    let n = values.len();
    if values.iter().any(|v| *v < 0) {
        if !trickster {
            return None;
        }
        let fun = (0..n).filter(|i| values[*i] < 0 && -values[*i] <= MAX_WIN_PLIES && offers[*i]);
        if let Some(i) = first_max(fun.map(|i| (i, (size_of(i), values[i])))) {
            return Some((i, None, WIN + values[i]));
        }
        return detour(turn, &values).map(|i| (i, Some(Reason::Steering), WIN + values[i]));
    }
    let drawn: Vec<usize> = (0..n).filter(|i| values[*i] == 0).collect();
    if drawn.len() < 2 {
        return None;
    }
    let seen: Vec<i64> = turn.previous.iter().map(|b| hash(b)).collect();
    let traps: Vec<f64> = drawn.iter()
        .map(|i| trap(&turn.outs[*i], true) - if seen.contains(&hash(&turned(&turn.outs[*i]))) { 0.5 } else { 0.0 }).collect();
    let top = traps.iter().copied().fold(f64::MIN, f64::max);
    if top <= 0.0 {
        return None;
    }
    let good: Vec<usize> = (0..drawn.len()).filter(|k| traps[*k] >= top - 1e-9).map(|k| drawn[k]).collect();
    Some((good[rng.below(good.len())], Some(Reason::Trap), 0))
}

/// styles._detour: a quiet winning move after which most answers let us win with a sacrifice. It may not repeat a position.
unsafe fn detour(turn: &Turn, values: &[i32]) -> Option<usize> {
    let seen: Vec<i64> = turn.previous.iter().map(|b| hash(b)).collect();
    let (mut best, mut chosen) = (0.5, None);
    for (i, out) in turn.outs.iter().enumerate() {
        let view = turned(out);
        if values[i] >= 0 || turn.quiet + 2 - values[i] > MAX_WIN_PLIES || seen.contains(&hash(&view)) {
            continue;
        }
        let (replies, _) = moves(&view);
        let mut chances = 0;
        for reply in &replies {
            let ours = turned(reply);
            if !ours.iter().any(|p| *p > 0) {
                continue;
            }
            let (options, _) = moves(&ours);
            let wins: Vec<bool> = options.iter().map(|o| (-MAX_WIN_PLIES..0).contains(&table::child_value(o))).collect();
            if !wins.contains(&true) {
                continue;
            }
            let (sacs, roms, shots) = (finders::analyse(&ours, 2, 3000), finders::find_rom(&ours), finders::find(&ours));
            chances += (0..options.len()).any(|k| wins[k]
                && (sacs[k].is_some_and(|s| s.real()) || roms.get(k).is_some_and(|r| r.is_some()) || shots.get(k).is_some_and(|s| s.is_some()))) as usize;
        }
        if !replies.is_empty() && chances as f64 / replies.len() as f64 > best {
            best = chances as f64 / replies.len() as f64;
            chosen = Some(i);
        }
    }
    chosen
}

/// styles._trap: share of the answers to a drawing move that lose, counting half for a trap one turn later
fn trap(out: &Board, deeper: bool) -> f64 {
    let (replies, _) = moves(&turned(out));
    let mut worth = 0.0;
    for reply in &replies {
        if table::child_value(reply) > 0 {
            worth += 1.0;
        } else if deeper {
            let (ours, _) = moves(&turned(reply));
            worth += 0.5 * ours.iter().filter(|o| table::child_value(o) == 0).map(|o| trap(o, false)).fold(0.0, f64::max);
        }
    }
    worth / replies.len().max(1) as f64
}
