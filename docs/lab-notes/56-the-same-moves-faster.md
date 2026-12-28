# 56. The same moves, faster

- **Question:** How much faster can the engine be with exactly the same moves?
- **Answer:** Training games 2.7 times (4.57 instead of 1.67 million positions an hour); Master in the browser 1.10 to 1.12. A cache shared by all engines gains 3% at best: not taken.
- **Status:** in use on the training PC
- **Topic:** Engine
- **Code:** `engine/src/network.rs`, `memory.rs`, `games.rs`, `makhos/learn/build.py`
- **Search:** speed, AVX-512, shared cache, shared table, one table for all, PGO, number of engines, แคช, เร็วขึ้น

27 December 2026

**Question.** How much faster can the engine become if every move, score and count stays exactly the same?

**Answer.** Training games come 2.7 times as fast: one engine makes 4.57 million positions an hour of processor time at 5,000 positions a search, before 1.67 million. About half of that is not new code but the 2.6 GB files of all endings with 6 pieces ([note 27](27-six-piece-table.md)) in place of the compact file. Master in the browser is 1.10 to 1.12 times as fast.

    python -m makhos.learn.build --training     the fastest program, for this PC only, used by training games and matches
    python -m makhos.learn.build                for any PC

## How it was measured

The PC was busy all the time, so seconds would mislead. The questions of real training games were recorded. Old and new program answered the same ones in turn, and the processor's own cycles were counted. Every answer was compared: move, score, depth, number of positions. The network is 1,024 wide unless said. The PC is a Ryzen 9600X; other processors will show other numbers.

## What helped

Each step against the one before it, or alone:

| Step | Speed |
|---|---|
| AVX-512 with VNNI for the network, chosen when the program starts | 1.08, and 1.05 for 512 wide |
| The table's entry is fetched from memory while the search looks at the position | 1.09 to 1.10 |
| No capture search for pieces that cannot capture; repetitions looked for only since the last capture or man's move | 1.07 |
| Profile-guided optimisation: the compiler sees real training games | 1.03 to 1.04 |
| Built for this processor only | 1.03 to 1.045 alone, 1.05 to 1.08 together with the profile |
| Compact file: what an earlier game unpacked is not unpacked again | 1.01 |
| Compact file: the memory is asked for all moves at once, answers after captures and unpacked blocks are remembered | 1.05 |
| The training games are played inside the program (`--games`), not by node through a pipe | 1.08 by the clock, 1.13 by processor time |

A processor without AVX-512 takes AVX2, one without that the plain loops, which are 3 to 4 times slower. The program for this PC only has a file of its own, `target/training`.

The games of `--games` are the same as those of `fast.mjs` from the same seed, byte for byte: 1,657 games in 4 settings, and `tests/test_games.py`.

**In the browser** Master is 1.10 to 1.12 times as fast with SIMD and 1.01 to 1.06 without (120 positions, 100,000 positions a search).

## What did not help

| Idea | Result |
|---|---|
| Clearing the table by counting on instead of writing 16 MB before each game | no gain (0.6% ± 0.4% slower); kept, as it does no harm |
| Another size of the table | 2^16 entries are 3.6% faster at 5,000 positions, but search less deep, which costs more. 2^22 gains nothing. 2^20 stays |
| Looking into the table before the moves are made | slower, 0.96 |
| Fetching the entry only when it will surely be needed | 1.045 instead of 1.09 |
| Large memory pages | need administrator rights: not done |
| Compact file asked only from depth 1 on | 7 to 8% faster, but at 5,000 positions the search gets less deep by about as much |

## A smarter table and order of moves

These change the search, so first the positions needed to the same depth were counted; only 5% fewer would have been worth a match. Below 1 is better. About 190 positions with 8 pieces or more, 50,000 positions a search:

| Idea | Everybody | Master (judges the moves first) |
|---|---|---|
| groups of 4 entries in a cache line, old and shallow ones go first | 0.999 ± 0.003 | 1.011 ± 0.015 |
| the move that refuted this move before is tried early | 1.020 ± 0.03 | 1.072 ± 0.05 |
| one ply less where the table knows no move | 0.994 ± 0.010 | 0.980 ± 0.013 |

None goes to a match at this length.

**Long searches are different.** With 1.5 million positions a search the usual table of 1 million entries is too small. Master, only 42 positions so far:

| | Positions to the same depth |
|---|---|
| groups of 4 | 0.76 (0.69 to 0.85) |
| table 4 times as large (`--cache=22`) | 0.84 (0.73 to 0.96) |
| table 16 times as large (`--cache=24`), 256 MB | 0.77 (0.69 to 0.85) |
| groups of 4 and 4 times as large | 0.76 (0.69 to 0.84) |
| one ply less where the table knows no move | 0.66 (0.62 to 0.71) |

A larger table does it without new code. "One ply less" searches some lines less deep, so fewer positions do not prove that it plays better: that needs a match, which has not been played.

Killer moves and a history that goes down were already tried in [note 36](36-smarter-search.md), without gain.

## How many engines at once

27 December 23:54 to 00:02, the PC quiet except for one training on the graphics card. Saved positions an hour, all engines together, `net_long` with the 6-piece files, each engine with a table of its own:

| Engines | 5,000 positions a search | 50,000 |
|---|---|---|
| 6 | 31.8 million | 3.48 million |
| 8 | 36.7 million | not measured |
| 10 | 41.0 million | 4.42 million |
| 12 | 42.2 million | 4.45 million |

The PC has 6 cores that each do two things at once. **10 is the number to use**: 12 gives 3% and 1% more and leaves nothing for the training beside it.

One table for all, 12 engines:

| Table | 5,000 | 50,000 |
|---|---|---|
| one each, 2^20 entries | 42.1 million | 4.45 million |
| one each, 2^16 | 43.4 million | not measured |
| one for all, 2^20 | 43.3 million | not measured |
| one for all, 2^24 | 40.5 million | 4.36 million |
| one each, kept from game to game | 42.1 million | 4.51 million |

No reason to share. The games did not become more alike (97 to 98% different boards everywhere), but a score can come from the repetitions of another game, and the gain is 3% at best.

`--threads` for one long search is not measured: it needs a quiet PC again.

## Checks

- 330 positions, all six characters, each with and without 6 pieces: all choices the same as before.
- Both browser engines: Master 330 of 330 as the program, everybody else 330 of 330 as before.

## Mistakes on the way

- The first comparison would have measured the old program twice: the build had failed and an old file was copied. The build script now deletes the old file first.
- `fast.py` failed without a file of starting positions. The new test found it.
- With the 6-piece files a won ending scores near 20,000, with the compact file about 3,000. Who mixes training data of both has to know that.
