# 65. A large network, faster

- **Question:** How much faster can the engine evaluate positions with the new, larger networks, if every move and score stays the same?
- **Answer:** The widest network runs 1.17 times as fast on this PC, 1.33 times with AVX2 and about 1.25 times in the browser with SIMD. It now has 0.74, 0.67 and 0.61 of the speed of v7.1 (before 0.65, 0.53 and 0.50). Finished rows for diagonals would gain nothing. Asking the network only near the window makes it faster still, but wins no more games.
- **Status:** built and tested on branch `fast-net`, every move as before; lazy evaluation was tried in matches and is not taken. The code for it is not in this repository yet
- **Topic:** Engine
- **Code:** `engine/src/network.rs`, `engine/src/lib.rs`
- **Search:** speed, NNUE, AVX2, AVX-512, wasm, first layer, kept sums, diagonals, segments, lookup table, clear positions, lazy evaluation, window, single bytes, plain loops, แคช, เร็วขึ้น

28 December 2026

**Question.** The networks of [note 64](64-patterns-in-the-network.md) judge better when they are wider and have a third layer, but they are slow. At equal time that eats the gain. How much of it comes back without changing a single score?

**Answer.** A good part, not all. The network with 2,048 neurons and a third layer runs 1.17 ± 0.02 times as fast as before on this PC, 1.33 ± 0.01 times with AVX2 and about 1.25 times in the browser with SIMD. Against v7.1 it still needs more time: 0.74 of its speed on this PC, before 0.65. The networks with 1,024 neurons and products are now at 0.94 to 1.01 of v7.1. Whether that is enough to win matches is not known: no match between them has been played for this note.

What papers and other engines say is in [note 66](66-papers-on-faster-networks.md).

## How it was measured

- The same boards with 8 pieces or more were asked in turn, 50,000 positions a search. The processor's own cycles were counted. The PC was busy, so each question was asked 6 to 8 times for the result below (5 to 6 times for most single steps) and the least was taken.
- Every answer was compared: move, score, depth, number of positions. **None differed** in the finished engine, in any build.
- The PC is a Ryzen 9600X. "AVX2" is the same PC with AVX-512 switched off by hand. A real processor without AVX-512 can show other numbers.
- "Before" is the last commit of `v8-design` (b5ab867), "now" is ec1ffbd or, where it says so, 6b5d5e3. The profile of the compiler ([note 56](56-the-same-moves-faster.md)) was not used in either.
- Cycles can only be compared inside one table.
- v7.1 is 1,024 wide, without products and patterns.

## The result

**The program for this PC only (AVX-512; training games and matches)**

| Network | Cycles for each searched position, before | Now | Gain | Share of the speed of v7.1, before | Now |
|---|---|---|---|---|---|
| v7.1 | 548 | 530 | **1.03** ± 0.02 | 1 | 1 |
| 1,024, products | 604 | 498 | **1.21** ± 0.03 | 0.91 ± 0.01 | 1.01 ± 0.02 |
| 1,024, products, third layer | 688 | 569 | **1.21** ± 0.03 | 0.84 ± 0.01 | 0.94 ± 0.02 |
| 2,048, products | 854 | 702 | **1.22** ± 0.03 | 0.71 ± 0.01 | 0.80 ± 0.02 |
| 2,048, products, third layer | 945 | 806 | **1.17** ± 0.02 | 0.65 ± 0.01 | 0.74 ± 0.01 |

**The program for any PC, with AVX2 (as a server without AVX-512 would run it)**

| Network | Cycles for each searched position, before | Now | Gain | Share of the speed of v7.1, before | Now |
|---|---|---|---|---|---|
| v7.1 | 562 | 506 | **1.11** ± 0.01 | 1 | 1 |
| 1,024, products | 688 | 549 | **1.25** ± 0.02 | 0.81 ± 0.01 | 0.93 ± 0.01 |
| 1,024, products, third layer | 719 | 542 | **1.33** ± 0.01 | 0.72 ± 0.01 | 0.86 ± 0.01 |
| 2,048, products | 829 | 639 | **1.30** ± 0.01 | 0.59 ± 0.01 | 0.72 ± 0.01 |
| 2,048, products, third layer | 913 | 685 | **1.33** ± 0.01 | 0.53 ± 0.01 | 0.67 ± 0.01 |

**The program for any PC, with AVX-512**

| Network | Cycles for each searched position, before | Now | Gain | Share of the speed of v7.1, before | Now |
|---|---|---|---|---|---|
| v7.1 | 414 | 389 | **1.06** ± 0.01 | 1 | 1 |
| 1,024, products | 465 | 389 | **1.20** ± 0.01 | 0.90 ± 0.02 | 1.00 ± 0.01 |
| 1,024, products, third layer | 501 | 421 | **1.19** ± 0.01 | 0.83 ± 0.01 | 0.93 ± 0.01 |
| 2,048, products | 579 | 482 | **1.20** ± 0.01 | 0.72 ± 0.02 | 0.81 ± 0.02 |
| 2,048, products, third layer | 622 | 526 | **1.18** ± 0.01 | 0.67 ± 0.01 | 0.73 ± 0.01 |

**Browser engine with SIMD, in node**

| Network | Billionths of a second for each searched position, before | Now | Gain | Share of v7.1, before | Now |
|---|---|---|---|---|---|
| v7.1 | 209 | 204 | 1.02 | 1 | 1 |
| 1,024, products | 262 | 235 | 1.11 | 0.80 | 0.87 |
| 1,024, products, third layer | 294 | 254 | 1.16 | 0.71 | 0.80 |
| 2,048, products | 374 | 305 | 1.23 | 0.56 | 0.67 |
| 2,048, products, third layer | 418 | 335 | 1.25 | 0.50 | 0.61 |

**Browser engine without SIMD, in node**

| Network | Billionths of a second for each searched position, before | Now | Gain | Share of v7.1, before | Now |
|---|---|---|---|---|---|
| v7.1 | 337 | 333 | 1.01 | 1 | 1 |
| 1,024, products | 466 | 432 | 1.08 | 0.72 | 0.77 |
| 1,024, products, third layer | 518 | 479 | 1.08 | 0.65 | 0.70 |
| 2,048, products | 722 | 742 | 0.97 | 0.47 | 0.45 |
| 2,048, products, third layer | 833 | 787 | 1.06 | 0.40 | 0.42 |

Gains were measured in pairs on 150 boards, shares with all five networks in turn in runs of their own on 100 boards; so a gain and its two shares need not fit exactly. For the browser each network was measured once in that way (40 and 12 boards): the margins are about ± 0.05 with SIMD and ± 0.1 without, so **without SIMD no gain is proven**.

- The table for any PC with AVX-512 was measured last (6b5d5e3, 100 boards, the PC quieter than before), the others on ec1ffbd. The step between them changes only this program.
- The share of v7.1 grows less than the gain, because v7.1 became faster, too.

## Where the time went

Before the changes, for each evaluated position of the network with 2,048 neurons and a third layer. The clock inside the program makes everything look slower than it is; only the shares count:

| Part | Ticks | Share |
|---|---|---|
| Adding rows, and the products | 1,262 | 50% |
| Finding out which rows change | 477 | 19% |
| Second layer | 420 | 17% |
| Third layer and the rest | about 380 | 15% |
| **Together** | **2,536** (v7.1: 1,249) | |

About one searched position in three is evaluated (0.32). Replaying 1.6 million recorded evaluations showed what costs: about 16 ticks for each KB of rows that is read, 29.5 KB in all, and about 300 ticks for wrong guesses of the processor at branches.

**Now** evaluation is 53% of a search for the widest network and 41% for v7.1 (AVX2: 60% and 43%), found by looking 13,000 times where the program is.

## What helped

Each step against the one before it:

| Step | Gain |
|---|---|
| **Start from the nearest of the last 32 evaluated positions**, not from the last two. 24% fewer bytes to read | 1.055 ± 0.03 for the widest network, nothing for v7.1 |
| **Changed rows found without loops**: tables and byte shuffles give the list directly, so there is nothing to guess. Rows of single bytes are added in twos | 1.12 ± 0.03 for the widest network, together with the step above |
| **AVX2: the products are made in the same pass as the sums**, and the second and third layer have code of their own | about 1.07 for the widest network |
| **The key of a position is changed with the move**, not worked out again; the table's entry of the next move is fetched before the current move is searched | with AVX2 v7.1 1.06 ± 0.02, widest network 1.03 ± 0.01 |
| wasm with SIMD: sums and products in one pass | about 1.07 for the widest network |
| **AVX-512 in the program for any PC: the sums stay in registers.** The compiler had run short of them and wrote the sums to memory and back for every row. Networks without patterns got a copy of the function without the part for single bytes; for the others one loop is written out | v7.1 from 0.97 to 1.05 of the start (± 0.02), widest network 1.09, 1,024 with third layer 1.05 |
| **Plain loops go in blocks**, row after row | 3.9 ± 0.4 times for the widest network, 2.75 ± 0.3 for v7.1. Still 2.3 times slower than AVX2 |

The number of kept positions, counted by replay (rows of two bytes + rows of one byte for each evaluation):

| Kept | Rows |
|---|---|
| last two, as before | 5.62 + 7.73 |
| 8 | 4.94 + 6.88 |
| 16 | 4.46 + 6.39 |
| **32** | **4.15 + 6.05** |
| 64 | 3.92 + 5.80 |
| 128 | 3.74 + 5.59 |

8 gave no speed (1.004), 16 and 32 the same (1.055). 64 is not better in the program: 1.009 ± 0.03 with AVX-512, about 0.96 with AVX2.

## What did not help

| Idea | Result |
|---|---|
| Sums with 16-bit halves alone, before the rows were added in twos | 0.993 ± 0.023 |
| All rows in two bytes, so that nothing has to be widened | 0.92: more bytes to read cost more than the widening |
| The list of active twos filled up to a multiple of four | 1.011 and 0.996: not proven, left out |
| The whole evaluation compiled in one piece for each kind of processor | 1.005 ± 0.013 in the program for any PC: taken out again |
| The table's entry fetched only from depth 1 on | 0.951 ± 0.017: slower |
| The entry of the next move fetched already before the first move | 1.000 ± 0.026. From the second move on 1.012 ± 0.020; that form stayed |
| Compiler told to use newer instructions (x86-64-v3, popcnt, bmi) in the program for any PC | 1 to 3%, and it would not start on older PCs: not done |

The program built for this PC alone was 1.10 to 1.14 times as fast as the one for any PC in one comparison of an earlier step. Newer instructions explain 1 to 3% of it. Much of the rest was the sums that the compiler kept in memory (see above).

## Finished rows for diagonals: counted, not built

The idea: a move changes many small rows. If the sum of all rows inside a piece of a diagonal is worked out once and kept, a move swaps fewer rows. The scores stay the same. Counted on the recorded evaluations, 2,048 wide, starting from the nearest of the last 32:

| How the rows are stored | Rows of two bytes + of one byte | KB for each evaluation | Different rows of two bytes |
|---|---|---|---|
| **single rows, as now** | 4.2 + 6.3 | 29.5 | 94 make 99% |
| pieces of 3 squares | 5.0 + 4.9 | 29.7 | 276 make 99% |
| pieces of 4 squares | 5.1 + 4.2 | 28.6 | 426 make 99% |
| pieces of 5 squares | 5.1 + 3.7 | 27.9 | 826 make 99% |
| whole diagonals | 7.3 | 29.3 | 11,427 occur |
| diagonals cut at 5 squares | 6.9 + 1.3 | 30.0 | 4,489 occur |
| new minus old in one row | 4.4 | 17.5 | 233,332 occur |
| new minus old, cut at 5 squares | 4.3 + 1.3 | 19.8 | 96,579 occur |

From the last two positions, as before, it was 38 KB. At 1,024 wide everything is half as many KB.

How often a store of so many rows would hold the one that is asked for:

| Rows in the store | 64 | 128 | 256 | 1,024 | 4,096 | 16,384 |
|---|---|---|---|---|---|---|
| whole diagonals | 0.605 | 0.770 | 0.868 | 0.971 | 0.995 | |
| cut at 5 squares | 0.669 | 0.834 | 0.927 | 0.991 | 0.999 | |
| new minus old | 0.185 | 0.246 | 0.321 | 0.499 | 0.694 | 0.832 |
| new minus old, cut | 0.231 | 0.316 | 0.420 | 0.650 | 0.840 | 0.930 |

Two bytes a number, 2,048 numbers: 1,024 rows are 4 MB, and one core has 1 MB of fast memory. The first form reads as many bytes as now, from slower memory. The second reads fewer, but with 1,024 rows in the store a third to a half of them would have to be worked out first. **Neither was built.** So this is an answer by counting, not by a clock.

## Clear positions, and lazy evaluation

Would something simpler than the network do where the position is clear anyway (note 66)? Share of the evaluated positions beyond so many men:

| Beyond | 1 man | 2 | 3 | 5 |
|---|---|---|---|---|
| v7.1, whole score | 77% | 53% | 26% | 5% |
| v7.1, only what the network adds | 43% | 22% | 8% | 0.4% |
| widest network, only what it adds | 43% | 19% | 5% | 0.4% |

(40,000 and 12,000 of the evaluations recorded in 100 searches of the widest network.)

**Would the search have decided the same?** At nearly every evaluated position (99.9%) the search only asks whether the score is above or below one number, the window. So 1.6 million evaluations each of v7.1 and of the widest network were recorded with their window, and the answer of the full score was compared with that of the table alone (a value for each piece on its square, no network) and of the material alone (man 1, king 3):

| Widest network. Positions where ... | Share of all | Table alone decides otherwise | Material alone |
|---|---|---|---|
| all | 100% | 7.4% | 11.0% |
| the full score is beyond 2 men | 54% | 0.65% | 1.5% |
| beyond 3 men | 25% | 0.14% | 0.24% |
| beyond 5 men | 5% | 0.01% | 0.02% |
| the table's score is beyond 2 men | 56% | 0.97% | 1.3% |
| beyond 3 men | 43% | 0.63% | 0.69% |
| beyond 5 men | 22% | 0.17% | 0.17% |
| **the table's score is 2 men or more outside the window** | **57%** | **0.38%** | |
| **3 men outside** | **44%** | **0.24%** | |
| 4 men outside | 33% | 0.13% | |
| 5 men outside | 23% | 0.04% | |

v7.1 gives nearly the same numbers (0.41% at 2 men outside the window, 0.26% at 3).

- The full score cannot be the test: it has to be worked out first. The table's score can.
- Better than "is the score large?" is **"is it far from the window?"**: more positions, fewer mistakes. No second network is needed. Older chess programs call this lazy evaluation.
- The table alone is off by 1.2 men on average, so nobody may read its score as a score.

What it could save **at most** by this estimate, if a skipped evaluation cost nothing:

| | Widest network | v7.1 |
|---|---|---|
| 2 men outside the window | 1.42 (AVX2 1.52) | 1.30 (AVX2 1.32) |
| 3 men outside | 1.30 (AVX2 1.36) | 1.22 (AVX2 1.23) |

## Lazy evaluation in matches: no proven gain

It was built and played (`--lazy=N`, on branch `lazy`, off by default). Where the search only asks "above or below?" and the table alone is N away from the window, the network is not asked. The search gets a bound on the near side, never the table's score, and nobody remembers it as the position's score. Never lazy: endings from the tables, positions with a capture open, the line that the root shows, the scores of all moves, scores for training.

200 boards, 50,000 positions a search, in the program for this PC:

| Distance | v7.1: speed | Widest network: speed | Depth, v7.1 and widest | Another move, v7.1 and widest |
|---|---|---|---|---|
| 2 men | 1.32 ± 0.02 | 1.50 ± 0.03 | -0.06 ± 0.10 and -0.05 ± 0.09 | 14% and 14% |
| 3 men | 1.24 ± 0.02 | 1.38 ± 0.03 | -0.02 ± 0.09 and -0.08 ± 0.10 | 11% and 15% |
| 4 men | 1.18 ± 0.01 | 1.27 ± 0.02 | -0.05 ± 0.09 and -0.14 ± 0.09 | 15% and 13% |

(1.50 is more than the "at most" above. That estimate counted time inside the evaluation only; the reason for the difference was not looked for.) For comparison: 4% more positions change the move in 0.5% of the boards, 30% more in 2 to 5%.

**In whole games the gain in speed is smaller:** about 1.2 for v7.1 at 2 men and 1.15 at 3, about 1.3 and 1.2 for the widest network. Late positions with few pieces ask the network less. So the positions for equal time were set by the time that both sides really used in short matches before; the last column is how well that worked.

Same program, same network on both sides, the usual engine with 50,000 positions, 4,000 games each:

| Network | Distance | Openings | Positions for the lazy side | Result | Time used against the other |
|---|---|---|---|---|---|
| v7.1 | 2 men | random | 60,000 | 49.75% ± 0.77 | 0.98 |
| v7.1 | 2 men | level | 60,000 | 49.73% ± 0.59 | 1.02 |
| v7.1 | 3 men | random | 57,500 | 50.21% ± 0.81 | 0.99 |
| v7.1 | 3 men | level | 57,500 | 50.24% ± 0.58 | 1.03 |
| widest | 2 men | random | 67,500 | 50.11% ± 0.75 | 0.99 |
| widest | 2 men | level | 65,000 | 50.14% ± 0.51 | 1.01 |
| widest | 3 men | random | 63,000 | 50.24% ± 0.74 | 1.03 |
| widest | 3 men | level | 60,500 | 50.50% ± 0.48 | 1.02 |
| **v7.1, not lazy** | none | random | 57,500 | 51.34% ± 0.75 | 1.14 |
| **v7.1, not lazy** | none | level | 57,500 | 50.22% ± 0.47 | 1.14 |

Both kinds of openings together:

| | Result |
|---|---|
| v7.1, 2 men | 49.74% ± 0.49 |
| v7.1, 3 men | 50.23% ± 0.50 |
| widest network, 2 men | 50.12% ± 0.45 |
| widest network, 3 men | 50.37% ± 0.44 |
| v7.1, simply 15% more positions | 50.78% ± 0.44 |

- 15% more positions are worth about 0.8% of the points. The lazy engine gets as many more and shows 0.2%, so the few wrong answers (0.2 to 0.4% of the evaluations) seem to eat most of what the speed brings. The two margins overlap; this is likely, not proven.
- The best single result, 50.50% ± 0.48, is one of eight and got 1.5% more time. It proves nothing.
- **Not taken.** 4 men was not played: less speed, and the most that could come out is smaller than what 4,000 games can show.
- It could come back with a better cheap score than the table alone, which is off by 1.2 men on average.

## Zeros behind the first layer

After the products few numbers are not zero: 9.6% (2,048 with third layer), 10.3% (2,048), 14.2% (1,024 with third layer), 14.6% (1,024). The second layer takes them in twos. Would another order of the neurons put the zeros together?

| Blocks that are not all zero | As trained | Sorted by frequency | Best order found |
|---|---|---|---|
| 2,048 and third layer, twos of 512 | 93.1 | 90.5 | 86.5 |
| 2,048, twos of 512 | 99.6 | 96.9 | 93.5 |
| 1,024 and third layer, twos of 256 | 67.3 | 64.2 | 61.7 |
| 1,024, twos of 256 | 69.0 | 66.4 | 64.2 |
| 2,048 and third layer, fours of 256 | 84.7 | 77.4 | 71.9 |
| 2,048, fours of 256 | 90.0 | 83.3 | 77.5 |
| 1,024 and third layer, fours of 128 | 58.5 | 53.4 | 49.0 |
| 1,024, fours of 128 | 59.9 | 54.4 | 50.9 |

In twos at most 6 to 8% of the second layer, about 1% of all. Not built.

## Rows of the pieces in single bytes: an idea for training

The rows of the pieces take two bytes a number and are now more than half of what is read. Their largest weight is 5.3 to 6.0. In one byte only 1.98 fits at today's fineness, and 1.9% of the weights are larger. What it would do to the winning chances (limit 0.005; now 0.0024 to 0.0028):

| | Change |
|---|---|
| cut at 1.98 | 0.022 to 0.032: too much |
| not cut, only rounded | 0.0038 to 0.0046 |
| half as fine, up to 3.97 | 0.0058 to 0.0086: too much |

So the finished networks cannot be changed. A training that keeps these weights below 1.98 could be: 29% fewer bytes, worked out from the counts about 6% faster. Not measured.

## In the browser

Node was measured, not a phone and not Safari. Newer instructions (relaxed SIMD) were not used: [caniuse](https://caniuse.com/wf-wasm-simd-relaxed) lists Safari on the iPhone without them.

## Sources

Read for ideas; no code was taken.

- Stockfish, folder `src/nnue` at commit bdd7e18, and [nnue-pytorch, docs/nnue.md](https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md)
- Rows of single bytes in twos: [Stockfish PR 7225](https://github.com/official-stockfish/Stockfish/pull/7225)
- Plain loops in blocks: [PR 7443](https://github.com/official-stockfish/Stockfish/pull/7443)
- Kept sums found again: [PR 7533](https://github.com/official-stockfish/Stockfish/pull/7533)
- Only what is not zero: [PR 4612](https://github.com/official-stockfish/Stockfish/pull/4612); order of the neurons: [PR 4620](https://github.com/official-stockfish/Stockfish/pull/4620)
- Fast memory of this kind of processor: [Chips and Cheese](https://old.chipsandcheese.com/?p=35152)

## Mistakes on the way

- The first measurements took every question once and scattered by 2.5%. The least of several is much steadier.
- Leaving a part out to see what it costs misled: the sums stayed at their start, and the second layer then had another amount of work. Those numbers are not used here.
- The first table of the finished engine said 1.13 for v7.1 in one build and 0.98 in another. It was measured again in pairs, with more repeats.
- After the last trial the source was newer than the programs, and 47 tests were skipped. They were built again: 97 passed, none skipped.
- Keys after captures were wrong at first: an empty square has a key of its own in the list, which was never used until then. The comparison of answers found it (43 differed).
- The first commit made v7.1 slower in the program for any PC, and this note said "why is not known". It was noticed again when the engine was merged. The instructions showed it at once: a sum that goes to memory and back in the inner loop.
- A match first gave the lazy side 8 to 12% too much time, because its speed had been measured on boards from the start of games.
- At first only 19% of the positions counted as clear beyond 2 men. That was the network's part without the table.
