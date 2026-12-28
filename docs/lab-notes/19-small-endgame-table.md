# 19. An endgame table small enough for a browser

- **Question:** How small can the exact table for 5 pieces be?
- **Answer:** 18.2 MB instead of 216 MB, nothing lost. 4.9 MB without distances misses very long wins.
- **Status:** in use on the web
- **Topic:** Endgame tables
- **Code:** `makhos/engine/small_table.py`, `engine/src/table.rs`
- **Search:** small table, table.bin, compression, ตารางปลายเกม

**Question:** can the 216 MB endgame table shrink to under 20 MB without the engine failing to win won endgames?

**Answer:** yes. The complete table, every distance included, fits in **18.2 MB**. Without distances for 5 pieces it takes 4.9 MB and still wins almost everything, but not the longest wins. Code: `makhos/engine/small_table.py`.

## What makes it small

1. **Positions with a capture are not stored** (43% of the possible ones). Captures are forced and lead to at most 4 pieces, so one step gives the exact answer.
2. **Another order:** all squares for one set of pieces, then the next set. Neighbours then mostly have the same result.
3. **Distances only for lost positions.** A win is one ply longer than the quickest lost position it leads to. Losses always take an even number of plies, so half the number is enough.

| Win, draw, loss with 5 pieces (every 4th megabyte, scaled up) | zlib | lzma |
|---|---|---|
| Order of the full table, impossible positions left out | 11.9 MB | 7.8 MB |
| and without captures | 8.7 MB | 5.6 MB |
| New order, impossible positions left out | 7.1 MB | 5.7 MB |
| **New order and without captures** | **3.4 MB** | **2.9 MB** |

## Files

2 to 4 pieces keep every distance in all of them (1.4 MB). "Rough" distances are rounded down to a multiple of 4, 8 or 16 plies.

| 5-piece distances | File (zlib), bytes | Memory after loading |
|---|---|---|
| None | 4,921,398 | 51 MB |
| Steps of 16 plies | 8,121,468 | 109 MB |
| Steps of 8 | 10,965,948 | 109 MB |
| Steps of 4 | 14,110,728 | 109 MB |
| **Exact** | **18,223,774** | 109 MB |

With lzma the first would be 4.0 MB and the last 14.7 MB, but browsers have no built-in way to unpack it.

**Check:** all 145,859,644 possible positions compared with the full table. Wrong results: 0, for the file without distances and for the exact one. Wrong distances in the exact one: 0. The rough files were not checked this way.

## Playing out won positions

The winner uses the small table and starts with an empty memory. The loser uses the full table, takes any draw by repetition or the 50-ply rule that is offered, and otherwise plays the longest resistance. "Stall" means a loser that first of all avoids moves that restart the 50-ply count.
Moves that lose the win are filtered out with the table; none was played in any test. **Every failure is a draw by the 50-ply rule or repetition.**

Without exact distances a 5-piece win scores a fixed 100 men, changed a little by the evaluation, always below a win that is counted out. A rough distance decides first, the evaluation second.

Wins out of 500, with 2,000 positions per move:

| Table | Loser | Random wins | 21-40 plies | 41-50 | 51-79 | 80-99 |
|---|---|---|---|---|---|---|
| Full table (1,000 each; 555 for 80-99) | longest | 1,000 | 1,000 | 1,000 | 1,000 | 555 |
| Full table | stall | 1,000 | 1,000 | 1,000 | 1,000 | 555 |
| No distances | longest | 500 | 500 | 486 | 473 | **91** |
| No distances | stall | 500 | 499 | 490 | 488 | 240 |
| Steps of 16 | longest | 500 | 500 | 495 | 495 | 415 |
| Steps of 16 | stall | 500 | 500 | 496 | 498 | 451 |
| Steps of 8 | longest | 500 | 500 | 500 | 500 | 448 |
| Steps of 8 | stall | 500 | 500 | 500 | 500 | 469 |
| **Exact** | longest | 500 | 500 | 500 | 500 | **500** |
| **Exact** | stall | 500 | 500 | 500 | 500 | **500** |

Steps of 4, tested from 41 plies on: 500 and 500, then 463 of the longest wins (480 against "stall").

No distances, 50,000 positions per move, 200 games each, longest resistance:

| Random wins | 21-40 plies | 41-50 | 51-79 | 80-99 |
|---|---|---|---|---|
| 200 | 200 | 200 | 199 | **141** |

How rare the hard ones are, among 76,062,182 wins with 5 pieces: 41 plies or more is roughly 1%, over 50 plies 0.17%, 80 or more 555 positions.

**The 50-ply rule costs the full table nothing here.** We expected some wins to be impossible, but captures and men's moves restarted the count in time in all 9,110 baseline games, even in all 555 of the longest.

## With 6 and 7 pieces

300 random positions that the full engine had counted out as won (24 plies on average), 5,000 positions per move, against the full engine:

| Table | Won | Drawn |
|---|---|---|
| Full table | 298 | 2 |
| No distances | 297 | 3 |
| Steps of 16 | 298 | 2 |
| Steps of 8 | 298 | 2 |
| **Exact** | 298 | 2 |

The first way of scoring rough distances (as if they were real ones) won only 249 with steps of 16: the engine kept walking around between wins that looked equally close. The table above has the corrected scoring.

## Speed

| | Full table | No distances | Exact |
|---|---|---|---|
| One lookup, random 5-piece position | 0.26 microseconds | 2.5 (result) | 10.0 (distance) |
| Search with 6 to 8 pieces, positions per second | 311,000 | 262,000 | 266,000 |

The exact small table searched the same 4,241,744 positions to the same depth as the full one, about 15% slower. Measured while other work was running, so the speeds are rough. Loading takes 5 to 6 s here, mostly for filling in the captures with 2 to 4 pieces.

## Decision

- **Ship the exact file, 18.2 MB.** It is under the limit and behaves like the full table. The engine needs no new way of scoring.
- **For *Flash* or a slow connection: the 4.9 MB file.** It wins ordinary endgames; what it misses are very long wins that hardly any player would hold. It can start the game while the large file loads.
- Rough distances are not worth it: they save 4 to 10 MB and still miss some of the longest wins.

## Honest limits

- Nothing has run in a browser yet. Loading time and 109 MB of memory on a phone are unknown.
- 500 wins out of 500 still allows a failure rate of up to about 0.6%. For the exact file this matters little, since every entry was checked.
- The two losers are strong, but neither is the best possible defence under the 50-ply rule. That would need another table, so "every win is possible under the rule" is not proven.
- The search used here is a copy of `alphabeta.py` with another endgame part (`SmallTableEngine`). It has only `search`, not `analyse`, which the styles need.
