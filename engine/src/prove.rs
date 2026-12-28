//! Proof instead of judgement: does the side to move win a position against every defence? Native engine only.
//!
//! Proof-number search down to the endgame tables. Nothing in it rests on the network, which only says where to look first.
//!   won     the attacker has an answer to everything. Repeating a position never counts as a win, so this is certain.
//!   holds   the defender has an answer to everything: a table draw, a win, or going round for ever. Results kept from other
//!           paths can be wrong about going round, so the answer is walked through again from the start, until every
//!           position it leads to has an answer in it as well (`check`). Only then it is given.
//! Neither knows the 50-ply rule: a "win" could in theory be stopped by it.
use crate::{evaluate, files, generate, hash, table, turned, Board, MAX_MOVES};
use std::collections::HashSet;

const NEVER: u32 = 1 << 30;
const DEEPEST: usize = 600; // moves on one path
const WAYS: usize = 4;
const DEFENDER: i64 = 0x5bd1_e995_9d1c_a3b7; // the same board is another question when the defender is to move

/// How much is still to do: `win` to prove a win, `hold` to prove there is none. One is 0 when it is proven
#[derive(Clone, Copy, Default, PartialEq)]
struct Todo {
    win: u32,
    hold: u32,
}
const WON: Todo = Todo { win: 0, hold: NEVER };
const HELD: Todo = Todo { win: NEVER, hold: 0 };

#[derive(Clone, Copy, Default)]
struct Kept {
    key: i64,
    todo: Todo,
    work: u32,
    by: u16, // number of the move that proved it, counted as `generate` does
}

struct Child {
    board: Board,
    key: i64,
    todo: Todo,
}

pub(crate) struct Prover {
    kept: Vec<Kept>,
    path: Vec<i64>,
    on_path: Vec<u8>, // by the low bits of the key: how many such are on the path
    pub nodes: u64,
    limit: u64,
    outs: Box<[Board; MAX_MOVES]>,
    acts: Box<[i16; MAX_MOVES]>,
}

fn key(board: &Board, attacks: bool) -> i64 {
    unsafe { hash(board) ^ if attacks { 0 } else { DEFENDER } }
}

/// What the rules and the tables say without looking further
fn known(board: &Board, attacks: bool) -> Option<Todo> {
    let (mut pieces, mut mine) = (0, 0);
    for &x in board {
        pieces += (x != 0) as i32;
        mine += (x > 0) as i32;
    }
    let v = match pieces {
        _ if mine == 0 => -1,
        2..=5 if mine < pieces => table::value(board),
        6 if files::covers(board) => files::lookup6(board),
        _ => return None,
    };
    if v == table::INVALID {
        return None;
    }
    Some(if (v > 0) == attacks && v != 0 { WON } else { HELD })
}

impl Prover {
    /// megabytes: memory for results
    pub fn new(megabytes: usize) -> Prover {
        let entries = (megabytes << 20) / std::mem::size_of::<Kept>();
        let size = (entries + 1).next_power_of_two() / 2;
        Prover { kept: vec![Kept::default(); size.max(WAYS)], path: vec![], on_path: vec![0; 1 << 16], nodes: 0, limit: 0,
                 outs: Box::new([[0; 32]; MAX_MOVES]), acts: Box::new([0; MAX_MOVES]) }
    }

    fn place(&self, key: i64) -> usize {
        (key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize >> 20 & (self.kept.len() - 1) & !(WAYS - 1)
    }

    fn look(&self, key: i64) -> Option<Todo> {
        let at = self.place(key);
        self.kept[at..at + WAYS].iter().find(|k| k.key == key).map(|k| k.todo)
    }

    fn keep(&mut self, key: i64, todo: Todo, work: u32, by: usize) {
        let at = self.place(key);
        let ways = &mut self.kept[at..at + WAYS];
        let i = ways.iter().position(|k| k.key == key).unwrap_or_else(|| (0..WAYS).min_by_key(|&i| ways[i].work).unwrap());
        for k in ways.iter_mut() {
            k.work -= k.work / 8; // old results have to make room at some time
        }
        ways[i] = Kept { key, todo, work: work.max(1), by: by as u16 };
    }

    fn repeats(&self, key: i64) -> bool {
        self.on_path[key as usize & 0xffff] > 0 && self.path.contains(&key)
    }

    fn children(&mut self, board: &Board, attacks: bool) -> Vec<Child> {
        let n = generate(board, &mut self.outs, &mut self.acts);
        (0..n)
            .map(|i| {
                let board = turned(&self.outs[i]);
                let key = key(&board, !attacks);
                let todo = if let Some(t) = known(&board, !attacks) {
                    t
                } else if self.repeats(key) {
                    HELD
                } else if let Some(t) = self.look(key) {
                    t
                } else {
                    // The better the attacker stands, the less there is to do for a win
                    let s = unsafe { evaluate(&board) } * if attacks { -1 } else { 1 };
                    Todo { win: 1 + (-s).clamp(0, 600) as u32 / 12, hold: 1 + s.clamp(0, 600) as u32 / 12 }
                };
                Child { board, key, todo }
            })
            .collect()
    }

    /// Works on a position until it is decided or more is left to do than the limits
    fn search(&mut self, board: &Board, attacks: bool, own: i64, most: Todo) -> Todo {
        self.nodes += 1;
        let before = self.nodes;
        let mut kids = self.children(board, attacks);
        if kids.is_empty() {
            return if attacks { HELD } else { WON };
        }
        if self.path.len() >= DEEPEST {
            return HELD; // no win that short; `check` looks at it again
        }
        self.path.push(own);
        self.on_path[own as usize & 0xffff] += 1;
        let (mut todo, mut by);
        loop {
            // For the side to move one child is enough (`one`), the other side needs all. `all` is the hardest and one for each
            // other child, not the sum: many moves lead to the same positions
            let one = |t: Todo| if attacks { t.win } else { t.hold };
            let all = |t: Todo| if attacks { t.hold } else { t.win };
            let (mut best, mut second, mut at, mut hardest, mut open) = (u32::MAX, NEVER, 0, 0, 0);
            for (i, c) in kids.iter().enumerate() {
                let x = one(c.todo);
                if x < best || (x == best && all(c.todo) < all(kids[at].todo)) {
                    second = best;
                    best = x;
                    at = i;
                } else {
                    second = second.min(x);
                }
                hardest = hardest.max(all(c.todo));
                open += (all(c.todo) > 0) as u32;
            }
            by = at;
            let rest = if best == 0 { NEVER } else if open == 0 { 0 } else { (hardest + open - 1).min(NEVER - 1) };
            todo = if best == 0 {
                if attacks { WON } else { HELD }
            } else if open == 0 {
                if attacks { HELD } else { WON }
            } else if attacks {
                Todo { win: best.min(NEVER - 1), hold: rest }
            } else {
                Todo { win: rest, hold: best.min(NEVER - 1) }
            };
            if best == 0 || open == 0 || todo.win >= most.win || todo.hold >= most.hold || self.nodes >= self.limit {
                break;
            }
            let (most_one, most_all) = if attacks { (most.win, most.hold) } else { (most.hold, most.win) };
            let a = most_one.min(second.saturating_add(second / 4 + 1)); // a little more, not to change all the time
            let b = most_all.saturating_sub(open - 1).max(all(kids[at].todo) + 1);
            let limits = if attacks { Todo { win: a, hold: b } } else { Todo { win: b, hold: a } };
            let (next, k) = (kids[at].board, kids[at].key);
            kids[at].todo = self.search(&next, !attacks, k, limits);
        }
        self.path.pop();
        self.on_path[own as usize & 0xffff] -= 1;
        self.keep(own, todo, (self.nodes - before).min(u32::MAX as u64) as u32, by);
        todo
    }

    fn solve(&mut self, board: &Board, attacks: bool) -> Todo {
        if let Some(t) = known(board, attacks) {
            return t;
        }
        self.path.clear();
        self.on_path.fill(0);
        self.search(board, attacks, key(board, attacks), Todo { win: NEVER, hold: NEVER })
    }

    /// Walks through the defence. True: every position it can lead to has an answer in it. False: the limit was reached.
    /// None: a kept result was wrong and is corrected now
    fn check(&mut self, board: &Board, attacks: bool) -> Option<bool> {
        let mut seen = HashSet::new();
        let mut open = vec![(*board, attacks)];
        seen.insert(key(board, attacks));
        while let Some((board, attacks)) = open.pop() {
            self.nodes += 1;
            if self.nodes >= self.limit {
                return Some(false);
            }
            self.path.clear();
            self.on_path.fill(0);
            let n = generate(&board, &mut self.outs, &mut self.acts);
            let kids: Vec<Board> = self.outs[..n].iter().map(turned).collect();
            if attacks {
                for (i, b) in kids.into_iter().enumerate() {
                    match known(&b, false) {
                        Some(t) if t == WON => {
                            self.keep(key(&board, true), WON, 1000, i);
                            return None;
                        }
                        Some(_) => {}
                        None => {
                            if self.look(key(&b, false)) == Some(WON) {
                                self.keep(key(&board, true), WON, 1000, i);
                                return None;
                            }
                            if seen.insert(key(&b, false)) {
                                open.push((b, false));
                            }
                        }
                    }
                }
                continue;
            }
            // The defender needs one answer, best one that is settled already
            if kids.iter().any(|b| known(b, true) == Some(HELD) || seen.contains(&key(b, true))) {
                continue;
            }
            let own = key(&board, false);
            let mut found = kids.iter().find(|b| known(b, true).is_none() && self.look(key(b, true)) == Some(HELD)).copied();
            if found.is_none() {
                for b in &kids {
                    if known(b, true).is_some() {
                        continue;
                    }
                    let t = self.solve(b, true);
                    if t == HELD {
                        found = Some(*b);
                        break;
                    }
                    if self.nodes >= self.limit {
                        return Some(false);
                    }
                }
            }
            match found {
                Some(b) => {
                    if seen.insert(key(&b, true)) {
                        open.push((b, true));
                    }
                }
                None => {
                    self.keep(own, WON, 1000, 0); // every answer is known to lose
                    return None;
                }
            }
        }
        Some(true)
    }

    /// 1: the side to move wins (attacks) or loses (not attacks); -1: it does not; 0: not found out with so many positions
    pub fn prove(&mut self, board: &Board, attacks: bool, nodes: u64) -> i32 {
        self.nodes = 0;
        self.limit = nodes;
        loop {
            let t = self.solve(board, attacks);
            if t == WON {
                return 1;
            }
            if t != HELD {
                return 0;
            }
            match self.check(board, attacks) {
                Some(true) => return -1,
                Some(false) => return 0,
                None => {}
            }
            // the wrong result may have been copied to positions above it, the start among them
            let k = key(board, attacks);
            let at = self.place(k);
            for e in &mut self.kept[at..at + WAYS] {
                if e.key == k {
                    *e = Kept::default();
                }
            }
        }
    }

    /// The board after the move that decides a position proven before, seen by the other side; empty if it is not kept
    pub fn answer(&mut self, board: &Board, attacks: bool) -> Board {
        let own = key(board, attacks);
        let at = self.place(own);
        let Some(k) = self.kept[at..at + WAYS].iter().find(|k| k.key == own && (k.todo == WON) == attacks && (k.todo == WON || k.todo == HELD)).copied() else {
            return [0; 32];
        };
        let n = generate(board, &mut self.outs, &mut self.acts);
        if (k.by as usize) < n { turned(&self.outs[k.by as usize]) } else { [0; 32] }
    }

    pub fn forget(&mut self) {
        self.kept.fill(Kept::default());
    }
}
