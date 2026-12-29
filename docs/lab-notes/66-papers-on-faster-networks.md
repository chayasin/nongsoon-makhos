# 66. What papers and other engines say about faster networks

- **Question:** Is there a known way to make a network like ours much faster, and what does it cost?
- **Answer:** Yes, several, but no single one fits as it is. Closest is Rapfi (Gomoku): it works out whole line patterns before the game and only looks them up. Other engines report 1 to 27% for single steps. What we measured on our own engine is in note 65.
- **Status:** reading done on 28 December 2026; the steps that keep every move are built (note 65); finished rows for diagonals were counted and rejected. The code for it is not in this repository yet
- **Topic:** Engine
- **Code:** `engine/src/network.rs`
- **Search:** papers, diagonals, data structure, NNUE, inference, Rapfi, Mixnet, codebook, lookup table, sparse, small network, MADDNESS, relaxed SIMD, เร็วขึ้น, งานวิจัย

28 December 2026

**Why.** The new design (note 64, still on the branch `v8-design`) judges better when it is twice as wide and has a third layer, but then it runs at 0.64 of the speed of v7.1. At equal time that eats most of the gain. The owner asked whether research knows a faster way with some trade-off.

## How sure is each line?

- **Read:** the source itself was read, or the sentence was in the search result.
- **Helper:** read by the helper who works on the speed, not checked a second time.
- **Our idea:** follows from a source, not measured by anybody.

## 1. Look the answer up instead of working it out

**Rapfi: Distilling Efficient Neural Network for the Game of Gomoku**, 2025, [arXiv 2503.13178](https://arxiv.org/abs/2503.13178). Read, except the appendix and the conclusion.

- A larger network looks at a line of 11 squares. Before the game its answer for every possible line is written into a table: 397,488 patterns, 28 MB for the small network, 55 and 111 MB for the larger ones.
- A move swaps only the entries of the lines it touches.
- Alpha-beta search looks at 428,000 positions a second with the small one, 257,000 and 104,000 with the larger ones. An ordinary deep network (4 blocks, 64 wide) reaches 1,758.
- **The trade-off:** the largest table was not stronger than the smaller ones, "likely due to the higher codebook update cost". The same thing happens to us with the 2,048 wide network.
- **Not in the paper:** a comparison with a network like ours, which is already fast. The large factors are against ordinary deep networks. Do not expect them here.

**For us (our idea).** A move changes about 13 rows of the first layer today: 5.6 of pieces and 7.7 of three in a row. A piece of a diagonal, for example 4 squares with 5 states each (625 cases), could hold the finished sum of all rows inside it. A move would then swap a few entries, and every score would stay exactly the same.
The danger is memory: 625 cases x 2,048 numbers x 2 bytes = 2.5 MB for each piece of a diagonal, and the fast memory of one core is 1 MB. So the bytes are counted on paper first.

**Pattern tables in Othello.** The strong Othello programs use tables of patterns with up to 10 squares, from Logistello down to Edax and Egaroucid ([explanation](https://www.egaroucid.nyanyan.dev/en/technology/explanation/)). Egaroucid's author reports that a test network of our kind judged worse there: an error of about 5.4 stones against 3.5. Read in the search result only. It supports "patterns help", which note 64 found for makhos too.

## What is special about makhos: whole diagonals

The owner's thought: makhos differs from other board games, so it may have a very fast data structure of its own. Counted on 1.9 million boards of our training games:

- The board is 15 diagonals, with 1, 3, 5, 7, 7, 5, 3, 1 squares one way and 2, 4, 6, 8, 6, 4, 2 the other way. Every square lies on exactly two.
- Every three in a row of note 64 lies inside one diagonal.
- 585,935 different contents are possible. **Only 21,098 occurred.**

| Share of all uses | Contents needed |
|---|---|
| 50% | 57 |
| 90% | 817 |
| 95% | 1,425 |
| 99% | 3,904 |

**Idea, counted and not built (see below).** Keep one finished row for each content of a diagonal. The first layer is then a sum of 15 rows, and a move without a capture changes 3 of them instead of about 13 rows today. Every score stays the same.

**A second gain, if it works:** whatever depends on one whole diagonal would cost nothing extra in play, for example a king's free line or a long capture. That is what Rapfi does for Gomoku.

**What can spoil it.** Positions inside a search are stranger than those of games. One row is 4 KB at 2,048 wide, so 3,904 rows are 16 MB, and the fast memory of a core is 1 MB. Fetching a row could cost more than the adding it saves. The helper counts this first.

**The count on real searches says no gain in speed.** The helper replayed 1 to 1.6 million real evaluations of the 2,048 wide network, always starting from the nearest of the last 32 evaluated positions:

| How the rows are stored | Rows to add | KB to read for each evaluation |
|---|---|---|
| single rows, as now | 4.2 wide + 6.3 narrow | 29.5 |
| finished rows of whole diagonals | 7.3 wide | 29.3 |
| diagonals cut at 5 squares | 6.9 wide + 1.3 narrow | 30.0 |

There are fewer rows, but they are twice as wide, and they come from a larger and slower memory: a store of 1,024 rows holds 97% of what is asked for. So nothing is built. What stays possible: more knowledge about each diagonal at about today's cost, not for nothing.

The counting script is `results/66-count-diagonals.py`.

## 2. Do less of the same work

| Step | What others report | Source | For us |
|---|---|---|---|
| Skip zero inputs of the layer behind the first, in blocks | up to 10% on PCs, about 8 to 27% on ARM | [Stockfish 38e6166](https://github.com/official-stockfish/Stockfish/commit/38e61663d836e062af0bc002814ad5149c4b7729), [a6d9a30](https://github.com/official-stockfish/Stockfish/commit/a6d9a302b867a76c3df5b658de6206e77b649a4d), read | **we have it already**, in twos; 93 of 512 are not zero |
| Put neurons in an order in which zeros sit together | about 1% | Stockfish PR 4620, helper | counted: about 1% of all here, too; last in the queue |
| Two rows of single bytes for the price of about one | 5% with AVX2, 7% with AVX-512, 11% on older PCs (SSE4.1) | [Stockfish PR 7225](https://github.com/official-stockfish/Stockfish/pull/7225), read by the helper | being built |
| Keep earlier sums and start from the nearest one | related: a store of sums for each king place | [Stockfish discussion 5180](https://www.github.com/official-stockfish/Stockfish/discussions/5180), read; PR 7533, helper | being built; a replay of 1.6 million evaluations says 24% fewer bytes to add |

Finding the inputs that are not zero costs time too ([Cfish 204](https://github.com/syzygy1/Cfish/issues/204)); there 8 to 15% of them are not zero, with us about 18%.

## 3. Give up a little exactness

| Idea | What it costs | Source | For us |
|---|---|---|---|
| A small network where the position is clear, the large one where it is close | a second network; scores of both must fit together | [Stockfish PR 4915](https://github.com/official-stockfish/Stockfish/pull/4915), read | may gain most; counted on 40,000 evaluated positions: by the whole score of v7.1, 53% are beyond 2 men, 26% beyond 3, 5% beyond 5 (the 19% and 5% that stood here were only a part of the score). So it is worth a test later |
| Single bytes in the second layer | rounding | Stockfish, helper | later |
| Train with a penalty on neurons that are on | maybe some error | helper | only if the order of neurons leaves much to gain |
| Learned lookups instead of multiplying (MADDNESS), 2021 | an approximation | [arXiv 2106.10860](https://arxiv.org/abs/2106.10860), read in the search result | not planned: made for large matrices, "often" 100 times as fast there; our layers behind the first are small |

Each of these changes scores, so each needs matches at equal time, both kinds of openings.

## 4. In the browser

Newer instructions (relaxed SIMD) multiply single bytes faster. Chrome and Firefox have them, Safari is listed without ([caniuse](https://caniuse.com/mdn-webassembly_relaxed-simd)). Our second layer uses 16 bits, so they would only help after the step to single bytes, and two files would be needed. Low priority.

## Where our time goes

Measured by the helper for the 2,048 wide network with the third layer, ticks for each evaluated position (about 1 of 3 positions is evaluated):

| Part | Ticks |
|---|---|
| Adding rows, and the products | 1,260 |
| Finding out which rows change | 480 |
| Second layer | 420 |
| Third layer and the rest | 380 |
| **Together** | **2,540** (v7.1: 1,250) |

Half of the time is the adding, so the ideas that touch fewer rows come first.

## What was not found

- A paper that measures speed against strength for networks of this kind in checkers or draughts.
- Anything about makhos.

The search was short: seven searches, one paper read closely. "Not found" does not mean that it does not exist.
