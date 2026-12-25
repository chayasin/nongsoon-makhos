# Roadmap

What comes next, in which order, and why. Written 2026-12-25. Every step ends with something that works, so we can stop after any of them.

**Two goals that must not be mixed:** *Master* plays as strongly as possible. *Every other style* is fun and tempting to beat, and is judged by beautiful tricks and close games.
**Trickster is the main point of the project:** when two steps compete for time, it goes first.

## Order

Steps 1 and 2 run at the same time: the engine matches need only the computer, the cool search needs the thinking.

| # | Step | Result | Done when | Needs |
|---|---|---|---|---|
| 1 | **Finish the new engine** | Stronger Master; the base for everything below | The 512-wide network beats `net_v5` twice at equal time; the kept cache wins its match | This PC |
| 2 | **Cool search for Trickster** | It sets traps several moves ahead | More beautiful tricks per game than today, and no worse score against Master | This PC |
| 3 | **Freeze version 0.3** | A fixed reference to copy | Tests pass; 10,000 positions saved with move, score and depth | - |
| 3b | **Bitboards** | The engine about twice as fast (an estimate) | Same moves as today on millions of positions, and at least 1.5 times as fast in a full search | PC or Mac |
| 4 | **Small endgame table** | 216 MB becomes under 20 MB | Wins every tested won position without the distances of 5 pieces | This PC |
| 5 | **Browser engine** (Rust to WebAssembly) | Master runs on a phone, without a server | Same move, score and depth as Python on all 10,000 saved positions | Mac or PC |
| 6 | **Styles in the browser, with Flash and Full** | All six characters offline | Same choices as Python for the same random numbers; smooth on an ordinary phone | Mac or PC |
| 7 | **Publish the page** | Anyone can play by opening a link | The owner says yes | Free page hosting |

## Why this order

- **Bitboards after the freeze.** They must reproduce the engine exactly, so there has to be a fixed engine to reproduce.
- **Engine before browser.** The browser version is a copy. Everything changed in Python afterwards has to be done twice.
- **Cool search before browser.** It is what makes the game special, and trying ideas is far quicker in Python.
- **Freeze before copying.** Without saved answers nobody can tell whether the copy is right.
- **Small table before the browser engine.** If it does not work, the browser gets only 4 pieces (9.5 MB), and the engine should know that from the start.

## Steps in detail

### 1. Finish the new engine
- [x] Repair the start of training ([case study](network-that-could-only-say-yes.md)).
- [x] Faster evaluation: the 512-wide network is about 10% slower than the 192-wide one, no longer 30%.
- [x] Match: 512 against `net_v5` with the faster engine, twice: 54.3% both times. It is `net_v6`.
- [x] A network taught by the big one (`makhos/learn/teacher.py`): 51.7% and 50.4% against `net_v6`, not enough to replace it.
- [ ] A 512 taught by two teachers, with the round 9 games: trained, needs its two matches.
- [ ] Positions where the teachers disagree (208,222 found), scored by a deep search (also for Explorer).
- [x] Keep the cache between moves: 53.9% and 53.0%. `choose(..., keep=True)`, for an engine that plays one game at a time.

Stop here when a new idea brings less than about 2%. Later, if wanted: update only changed squares, 16-bit numbers, 1,024 wide.

### 2. Cool search
- [x] Built into Trickster's steering, three of its turns ahead: 35% more beauty per game, no fewer wins ([lab note 20](lab-notes/20-cool-search.md)).
- [ ] Choose among several possible tricks by the same beauty score.
- [ ] Learn from real games which traps people fall for.
- Look a few moves ahead along lines that stay sound for us, for positions in which a ทิ้งร่ม, a shot or a long chain works.
- Prefer lines where the opponent's natural move walks into it, and where avoiding it costs us almost nothing.
- Measure: tricks per game, pieces given per trick, score against Master, chances left for the player.
- Trickster first, then Risky (bigger traps) and Rival (traps one can see).

### 3. Freeze
- Save positions from openings, middle games, endgames and sacrifices, with the exact answers of the engine at several search sizes.

### 3b. Bitboards: a better data structure for the board

**Why.** Finding the legal moves is the largest cost: about 2.9 of 4.5 microseconds per position (measured on a busy PC, 512-wide network). The board is 32 separate
bytes, copied for every move and turned around square by square.

**The new board** is three 32-bit numbers, one bit per dark square: `mine`, `theirs`, `kings`.

| Operation | Today | With bitboards |
|---|---|---|
| Copy a position | 32 bytes | 12 bytes |
| Turn the board around | loop over 32 squares | reverse the bits of three numbers, swap two of them |
| Count pieces | loop | one instruction |
| Which men can move? | loop over men and directions | two shifts per direction, for all men at once |
| Is there a capture? (asked at every position) | try every piece | a few shifts for men; a loop only for kings |
| Moves | whole boards after the move | from, to, captured: board made only when the move is searched |

**Neighbours.** Rows are shifted by half a square, so a step has two forms. Moving towards row 0 from square `s`:

```
even row (0, 2, 4, 6):  s - 4  and  s - 3   (the second not from the last column)
odd row  (1, 3, 5, 7):  s - 5  and  s - 4   (the first not from the first column)
```

As shifts for all men at once, with masks for even and odd rows and for the edges. Sliding kings use a table of rays: for each square and direction the squares passed, in order.
The first piece on a ray decides, and it is captured only if the square directly behind it is empty.

**Order of work, each step checked before the next**

1. *Prototype (half a day of tests, no engine change).* Quiet moves, "is there a capture?", men's captures, king moves and captures. Compare the set of resulting boards with
   `tablebase.generate` on millions of positions: self-play, random boards, and boards full of kings and multiple captures.
2. **Gate:** go on only if finding moves is at least 3 times as fast. Otherwise stop, and keep the numbers as a lab note.
3. *Count test.* Number of positions after 1 to 10 half-moves from the start and from 100 difficult boards; both versions must agree exactly.
4. *Search.* Moves as numbers, capture check before generating anything, captures and the cached move first.
5. *Network.* Update only the changed squares: a move now says exactly which. Keep one running total per side, because the board is turned around after each move.
6. *Accept* when move, score and depth equal today's engine on the frozen positions, then a match at equal time.

**Where:** the prototype in Python with numba, because everything to compare with is there. If it passes the gate, write the full version in Rust: the same code then
serves the PC (called from Python) and the browser.

**Risks:** two capture routes that end on the same square, a king that turns during a capture, a man that captures onto the last row and must stop there, and
the difference between the number of an action and the board it leads to. These are the cases to collect for step 1.

### 4. Small endgame table
Measured on the real table (every eighth megabyte, then scaled up):

| Content for 5 pieces | Size |
|---|---|
| Distances, as now | 216 MB |
| Distances, compressed | about 53 MB |
| Win, draw, loss, compressed | **about 9 MB** |

2 to 4 pieces keep their distances (under 10 MB before compression). To test: play out won 5-piece positions, above all the longest wins, and count failures.

### 5 and 6. Browser
- Rust, because it is fast in WebAssembly and can also replace the numba code on Linux or Mac if it turns out quicker.
- Port in this order, comparing after each: rules, table lookup, evaluation, search, tricks, styles.
- The search runs in a background worker, so that the page never freezes.
- *Flash* = few positions per move and a small network; *Full* = as much as the phone can do in a second or two.
- Explorer and Risky ask an old network which moves are usual. It is slow, so it needs a small replacement.

### 7. Publish
- The page needs no server, no accounts and stores nothing about players.

## Can run alongside

- **Mac:** more training games, scored by deeper searches, with 8 to 12 pieces (the weakest part). Only the CPU is needed.
- **An NVIDIA card, if there is one again:** a bigger teacher. The present one has stopped improving.
- **Linux VM:** runs what is always on.

## Not now

- A teacher network in live games, a combination of two networks, an AlphaZero-style search on the GPU: interesting, but each is slower or a large project.
- Remembering network scores inside the search: tried, 0 to 4% faster.
