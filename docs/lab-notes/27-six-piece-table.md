# 27. A perfect table for 6 pieces: ready to build

- **Question:** Can we build an exact table for all 6-piece endings?
- **Answer:** Yes, in well under an hour, checked on every 5-piece position. What it is worth is in [28](28-native-engine.md).
- **Status:** in use on the training PC (2.6 GB); too large for a browser
- **Topic:** Endgame tables
- **Code:** `makhos/engine/tablebase6.py`, `engine/src/files.rs`
- **Search:** 6 pieces, tablebase, endgame, ตาราง 6 ตัว

**Question:** can we build an exact table for 6 pieces on this PC, without storing a long win as a draw?

**Answer:** yes, and it is much cheaper than expected: about 2.6 GB of disk, 2 to 3 GB of memory (calculated, not measured) and probably 10 to 30 minutes with 10 free threads. **The full table is not built yet.** Code: `makhos/engine/tablebase6.py`.

    python -m makhos.engine.tablebase6 --threads 10              # build; the same command goes on after an interruption
    python -m makhos.engine.tablebase6 --threads 10 --check 0    # then check every position

## Size

| Pieces | Order of the old table | New files | Possible positions |
|---|---|---|---|
| 5 | 206,209,024 | 144,823,784 | 139,450,808 |
| 6 | 3,711,762,432 | 2,564,601,732 | 2,426,085,676 |

One byte each. The new files leave out men on their promotion row and sides without pieces; only two men on one square are left as gaps.

## How it works

1. **By material.** 37 pairs of classes. A promotion leads to a class with one man less, so classes with few men come first. At most four files are in memory, about 0.9 GB.
2. **By the places of the men.** Men never go back. With the men fixed, only kings move: a small problem that mostly fits in the processor's cache. Threads take different ones.
3. **Backwards.** From each decided position to the positions before it. The old solver looks at every undecided position again for every ply.

**Long wins.** Distances are int16 while solving. Wins always take an odd number of plies and losses an even one, so half the distance is stored: one byte is used up to 250 plies, and a class with a longer win is written with two bytes. Nothing is cut off. Beyond 8,190 plies the build stops with an error.

**What the table promises.** Like the old one it ignores the 50-ply and repetition rules. A stored draw or loss never becomes a win under them. A stored win is certain up to 50 plies from a fresh count; a longer one needs captures or men's moves in time. With 5 pieces that never failed (note 19). With 6 it is unknown; the build reports how many wins take more than 50 plies.

## Proof

| Check | Positions | Wrong |
|---|---|---|
| 2, 3, 4 pieces, new against old table | 6,408,836 | 0 |
| **5 pieces, built from 4 only, against `tablebase_5.npy`, every distance** | **139,450,808 (all)** | **0** |
| 5 pieces with 1 and 2 threads | 44 files | the same bytes |
| 6 pieces, 5 kings against 1 king or 1 man: every position against its successors | 20,389,320 (all) | 0 |
| The same classes, one step with the reference rules | 4,800 | 0 |
| The same classes, engine search with the 5-piece table | 1,199 decided, 1 drawn | 0, all with the same distance |

Checking every position against its successors proves a layer if the table below is right and the move generator is: distances only go down, and a draw always has a move to a draw and none to a loss of the opponent.

The two 6-piece classes are easy ones (longest 14 plies). Long distances are tested with pretended promotions that win after 1,000 plies.

## Time

5 pieces: 98 s with 2 threads, while other work filled the PC (the old solver: about 10 minutes with 4).
6 pieces: a few random slices of each class were timed with made-up results behind the men's moves: **2,393 thread-seconds** for the classes with men. The same method gave 111 for 5 pieces, where the whole build with one thread took 107.

- Classes without men use one thread: about 2 to 3 minutes. With one man at most 4 threads have work.
- Ideal sum for 10 threads: about 8 minutes. 10 threads on 6 cores are slower than that, so **10 to 30 minutes**. With 2 threads beside training: about 30 to 50 minutes.
- Not measured: more than 2 threads.

## Using it (proposal, nothing built)

| Where | How | Size |
|---|---|---|
| Python | memory-mapped files, one lookup per class; only pages in use are loaded | 2.6 GB disk |
| Browser | results only, in blocks of 4 KB that are unpacked when asked for | roughly 60 to 100 MB |

The results of the whole 5-piece layer in the new order take 3.3 MB (zlib), 3.7 MB in separate blocks. 18 times as many positions make about 65 MB; the real number may differ a lot, because it depends on how many hard classes there are. Unpacked, five results per byte, they need 513 MB: too much for a phone.
Exact distances for the browser would be around 320 MB by the same scaling of the 18.2 MB file: too much.

Results without distances know that a position is won, not how to make progress. With 5 pieces that missed some of the longest wins (note 19), so the search needs the same scoring as there, and the exact 5-piece table behind it.

## Honest limits

- No class with men on both sides, and none with a long win, was built with 6 pieces. The same code was proven on such classes with 5.
- The largest distance with 6 pieces is unknown. If every class needed two bytes, the files would take 5.1 GB.
- What the table gains in strength is not measured.
