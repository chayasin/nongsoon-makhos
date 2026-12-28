# 29. Every 6-piece ending, small enough for a browser

- **Question:** Can a browser know every 6-piece ending?
- **Answer:** Yes: 17.7 MB instead of 2.6 GB, all 2,426,085,676 positions compared, none wrong. On the way the search became 1.4 times as fast.
- **Status:** in use on the training PC, in test on the website
- **Topic:** Endgame tables
- **Code:** `engine/src/compact.rs`, `compact_make.rs`
- **Search:** compact, six.bin, 6 pieces, ตาราง 6 ตัว

27 December 2026

**Question.** The full table of 6 pieces is 2.6 GB ([note 27](27-six-piece-table.md)). Can Master have it in a browser, by leaving out every position that follows from something else?

**Answer.** Yes, and nothing had to be given up: **17.7 MB** say who wins in all 2,426,085,676 positions, and all of them were compared with the full table: none differs. It needs 34 MB of memory. What is missing are the distances: the engine knows that it wins, not how fast.

    cd engine && cargo build --release --features native --bin makhos --target-dir target/native
    makhos --make-compact tablebase_5.npy table6 compact_6.bin      # 5 minutes with 2 threads
    makhos --check-compact tablebase_5.npy table6 compact_6.bin     # 12 minutes, every position

The file is for the browser too; `rust.py` and `fast.py` take its name as `six`. Without it nothing changes, and Trickster never uses it.

## What is left out, and why

| Left out | Share | How the engine finds it |
|---|---|---|
| Positions with a capture | about half | captures are forced and lead to the 5-piece table |
| One side to move of nearly every ending | nearly half of the rest | one move leads to a stored position, also after a promotion |
| Endings that are always won or lost | 9 of the 37 stored endings | one number for the ending |
| Distances | | the search makes progress by itself, see below |

Of the two sides the one with more pieces is stored, or with 3 against 3 the one with fewer men: its results are more alike. (1,2,2,1) takes a quarter of the space of (2,1,1,2).

## How the rest is written

1. The positions of an ending are cut into blocks of 128 places. A block is unpacked when somebody asks, up to the place asked for, and kept.
2. Each result is guessed first, from the results of its neighbours: the same position with one piece a step nearer to square 0. They come earlier in the same block. Seven small tables of weights for each ending look at the neighbours, at the squares of the kings and the men, at the tempo and at the last result.
3. An arithmetic coder writes only what the guess did not know. A block of right guesses takes no byte.

| Form of the ending (2,1,2,1), 108 million places | MB |
|---|---|
| one byte each | 108 |
| results, five in a byte | 21.6 |
| the same, zlib | 13.3 |
| captures and impossible boards free to be anything, zlib | 8.3 (estimate from a sample) |
| this coder | 5.1 |
| this coder, also asking the 5-piece table about every sacrifice | 3.4 |

The last line makes the whole file 10.8 MB instead of 17.4. **Dropped**: each block then costs hundreds of looks into the 5-piece table, and a search of 40,000 positions took 155 ms instead of 16.

## What part of it is worth its size

Endings in the order of use for each byte; 771,021 positions from our own games. The weights and the lengths of the blocks add up to 1.8 MB.

| Positions that occur | Results |
|---|---|
| 34% | 0.1 MB |
| 58% | 1.0 MB |
| 69% | 2.6 MB |
| 95.5% | 8.1 MB |
| 97.5% | 9.9 MB |
| 99.9% | 14.8 MB |
| 100% | 15.9 MB |

The plan was to choose one of these. All of it is below the 25 MB that were allowed, so the format has only one size. The endings with a lead of two or more, 67% of the full table, cost next to nothing here.

Could search replace a part of it? 3,000 positions from our games, 60,000 positions of search with 5-piece knowledge:

| Lead | Positions | Result known exactly |
|---|---|---|
| none | 2,154 | 85.2% |
| two pieces | 762 | 98.8% |
| four pieces | 84 | 100% |

So lopsided endings could be left to the search, but they are the ones that cost nothing.

## Speed

A block takes 4 to 11 µs, and a search met 1,700 of them for 40,000 positions, as much time as the search itself. So the last two plies of a search only ask for blocks that are unpacked already and otherwise use the network. A search that starts with 6 pieces always asks.

| 40,000 positions, 1,024 wide, 8 experts, from 7 and 8 pieces | without | with the file |
|---|---|---|
| browser engine with SIMD, first search of a position | 30 ms | 26 ms |
| without SIMD | 114 ms | 113 ms |
| as a program | 15 ms | 20 ms |

Loading takes 0.5 s in the worker, half of it the checksum and the weights. A file with one wrong bit is refused and the engine plays on without it.

## Winning without distances

A win reached by a capture counts as 30 men. If the root itself has 6 pieces, the search only follows moves that keep the result, counts the plies without progress, sees exact distances as soon as a piece falls, and lets the network say which of the won positions looks nearer to the end.

Won 6-piece endings from our own games, 40,000 positions a move, against the longest defence, that of the full table. The 50-ply rule counts:

| Plies to the win | with the file | with 5 pieces only |
|---|---|---|
| 1 to 34 | 180 of 180 | 180 of 180 |
| 35 to 49 | 59 of 60 | 57 of 60 |
| 50 and more | 58 of 60 | 46 of 60 |

One win of 35 to 49 plies became a draw, so "knows who wins" is not quite "wins". Wins that long are rare.

## Strength

Both sides `net_long` (1,024 wide, 8 experts), 40,000 positions a move, 800 pairs each.

| The compact file against | from openings | from level positions with 7 to 10 pieces |
|---|---|---|
| 5 pieces | **51.8% ± 0.9%** | **51.8% ± 0.6%** |
| the full table, 2.6 GB | 50.0% ± 1.0% | 49.9% ± 0.5% |

So the missing distances cost nothing that these matches can see. At equal time, as a program, the first row would be a little less: the search is slower there. In the browser it is not.

## Mistakes on the way

- The first check found a few wrong positions. The table was right: the check used two threads and one store of unpacked blocks. It now unpacks without the store.
- The store of scores of the network also kept the changed scores of won endings, and they outlived the search. A test that plays the same positions in the browser engine and the program found it, by one position of 3,572.
- `reset` has to forget the unpacked blocks too, or the same search is not the same twice.

# The engine itself

Asked for at the same time: a faster search with the same results. 40,000 positions a move, 30 positions of all phases, best of three, in turn; no move, score, depth or count differs.

| Change | with SIMD | without SIMD | program |
|---|---|---|---|
| Without SIMD: four sums or two outputs in one number of 64 bits, only neurons above 0 | | 2.03 | |
| One bitboard for each position; no list of moves for the last ply | 1.39 | 1.03 | 1.42 |
| The bitboard itself without SIMD; the phase from it | 1.02 | 1.06 | 1.01 |

Without gain: remembering 4 to 16 times as many scores (a first test said 7%, but it met its own positions again), not clearing the order of moves, turning the board by whole words.
