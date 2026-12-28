# 28. The engine as a program that knows every 6-piece ending

- **Question:** How fast is the engine as a program, and what are the 6-piece endings worth?
- **Answer:** 1.3 to 1.4 times the browser version, the same moves. Knowing 6 pieces scores 52.5% ± 1.1 from openings.
- **Status:** in use
- **Topic:** Engine
- **Code:** `engine/src/native.rs`, `makhos/engine/rust.py`
- **Search:** native engine, AVX2, time limit, larger memory, cache, ความเร็ว

27 December 2026

**Question.** The Rust engine runs as WebAssembly, also where no browser is involved: self-play and matches. How much faster is the same code as a program? And what is the finished 6-piece table ([note 27](27-six-piece-table.md)) worth in play?

**Answer.** 1.3 times as fast at 512 wide, 1.35 to 1.4 times at 1,024, with the same moves, scores, depths and node counts. Knowing 6 pieces scores **52.5% ± 1.1%** from openings and **52.5% ± 0.5%** from level positions with 7 to 10 pieces against the same engine that knows 5.

    cd engine && cargo build --release --features native --bin makhos --target-dir target/native
    python -m makhos.learn.fast match --native --six net --net makhos/engine/weights/net_v6.npz --pairs 800 --nodes 40000
    python -m makhos.learn.fast data --native --six both --minutes 60

Build it again after every change of its source; until then `rust.py` says so and uses node.

## What is new

- `engine/src/native.rs`: the program. It answers the requests of `makhos/engine/rust.mjs`, so `rust.py` can use either. Order there: program, node, Python.
- `network.rs`: the loops of the network with AVX2, twice as wide as in the browser. A processor without it gets the plain loops, chosen when the program starts.
- `files.rs`: `tablebase_5.npy` and the 70 files of 6 pieces, mapped into memory. Only pages in use are loaded and all processes share them. Either all 70 files are there or none is used.
- `fast.py --native`: self-play and matches with the program. Without it nothing changes.

## Speed

Thousand nodes per second, 40,000 nodes per position, positions with 7 pieces or more, in turn and in random order beside training on the same PC. Two runs; the level depends on what else runs, the ratio hardly does. Ratio: of the fastest time of each position.

| Width | WebAssembly | Program | Ratio | Program without AVX2 |
|---|---|---|---|---|
| 512 | 2,912 and 2,199 | 3,730 and 2,881 | 1.28 and 1.30 | 976 and 735 |
| 1,024 | 2,292 and 1,732 | 3,084 and 2,439 | 1.35 and 1.38 | 548 and 425 |

**A lookup costs nothing that can be seen.** With the 6-piece files the speed is the same (ratio 1.00 to 1.02), and with 7 or 8 pieces on the board nodes are 19% cheaper, because a lookup replaces finding the moves. This is with the files in memory; the first visits to a page have to wait for the disk, which was not measured.

## The 50-ply rule

The table ignores it. The engine counts how long only kings have moved: earlier positions with the same men and as many pieces.

- The win still fits before ply 50: a sure win, scored by its distance, so every move shortens it.
- It does not fit: 30 men minus the distance. Better than anything the network says, worse than a sure win, and still shorter with every move.
- Repetitions cannot happen on the way to a win, because the distance falls with every move.

400 random wins of 51 to 106 plies were played out, both sides with the table: **all 400 were won** under the 50-ply rule. A capture or a man's move always came in time.

## Strength

`net_v6` against itself, 40,000 nodes for each side (equal time within 1%; with few pieces the side with the table is even a little faster), every start twice with sides exchanged. Margins are 95%, counted by pairs.

| Starts | Games | Won / drawn / lost | Score |
|---|---|---|---|
| 4 to 8 random plies | 1,600 | 505 / 671 / 424 | **52.5% ± 1.1%** |
| 7 to 10 pieces, judged level (1 man or less) in old games | 2,400 | 482 / 1,555 / 363 | **52.5% ± 0.5%** |

A game ends at 5 pieces with the result of the table, as in all matches here.

**Tried and dropped: a drawn position is not just a draw.** All drawn moves score 0, so among them the engine takes the first. Instead it got up to 0.2 men for the side the network prefers, to keep chances alive. On the same starts: 52.3% ± 1.1% and 52.4% ± 0.5%. No difference, so draws stay 0.

## A time limit and a larger memory

Requests have a fifth number, the milliseconds a search may take (0: no limit), and `search`, `analyse` and `choose` take `seconds`. The Python engine can do it too.
`--cache=23` lets the program remember 8 million positions instead of 1 million. To the depth that the usual size reaches in 5 seconds, 33 positions, counted in nodes because the PC was busy:

| Positions remembered | Memory | Nodes (95%) |
|---|---|---|
| 1 million, as in the browser | 16 MB | 1 |
| 4 million | 64 MB | 0.86 (0.69 to 1.07) |
| 8 million | 128 MB | 0.63 (0.54 to 0.73) |
| 16 million | 256 MB | 0.71 (0.59 to 0.84) |

The default stays 20 (1 million), so that program and browser play the same moves.

## Checks

| Check | Number | Different |
|---|---|---|
| Program (AVX2 and plain) against WebAssembly: move, score, depth, nodes; 3 networks | 404 positions each | 0 |
| The same games in a match between two networks | 32 | 0 |
| Lookups in all 70 classes and with 2 to 5 pieces against Python | 22,810 | 0 |

## Limits

- Weights are kept in 16 bits. A network 1,024 wide with large weights did not fit and was cut: [note 58](58-the-network-that-was-cut.md).
- `previous_hashes` lists every earlier position once. In a real game that repeats positions the count is a little too low.
- Linux and Mac: the code for them is there but was never built.
- Trickster gets exact scores with 6 pieces as well. Whether that makes him less fun is not measured.
