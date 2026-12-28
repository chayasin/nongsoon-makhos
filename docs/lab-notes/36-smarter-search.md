# 36. Smarter searches

- **Question:** Is it stronger to judge the moves first and then choose the depth, or to search best first?
- **Answer:** Judging first: 51.3% ± 0.9. Best first loses clearly: 46.3% ± 1.4 at the root, trees less.
- **Status:** in use for Master: judge first; best-first search rejected
- **Topic:** Engine
- **Code:** `engine/src/lib.rs` (`LOOKS`), `cores.rs`
- **Search:** look first, best-first, MCTS, several cores, killer moves, history

Question: people do not look at everything equally deep. They judge a move first, then decide how far to follow it. Does our search get stronger that way, or with a best-first search instead of alpha-beta?

Both sides `net_long` (1,024 wide, 8 experts), pairs of games from the same random opening with colours swapped, as a program with the 5-piece table. About 40,000 positions a move; the side that handles fewer positions a second gets fewer. "±" is 95%.

How far to trust the times: most of these matches were played while the PC was busy. The two speeds were measured in turn, a moment apart, but still under load. For the look first the speed was measured again later, best of nine, also not on an idle PC.

## Judge first, then choose the depth

From depth 5 on, every quiet move gets a first look: what the search already knows about it, else the network, after the best capture if there is one. Moves far behind the best look are searched up to two plies less deep, moves close to it one ply deeper than before.

| Match | Pairs | Positions | Score |
|---|---|---|---|
| margin 0.4 men, screen | 800 | equal time | 51.0% ± 1.4% |
| margin 0.4 men, new games | 1,600 | 38,078 against 40,000 | 50.8% ± 1.0% |
| margin 0.2 men, the best of several screens | 800 | equal time | 52.6% ± 1.4% |
| margin 0.2 men, new games | 1,600 | 37,003 against 40,000 | 51.8% ± 1.0% |
| margin 0.2 men, new games | 800 | 36,000 against 40,000 | 50.4% ± 1.4% |
| margin 0.2 men, level positions with 7 to 10 pieces | 800 | 37,000 against 40,000 | 50.4% ± 0.6% |
| margin 0.2 men, the deciding match | 1,600 | 36,000 against 40,000 | **51.3% ± 0.9%** |

It handles 0.90 times as many positions a second as a program, 0.92 in the browser, 0.97 without SIMD; hence 36,000. The rule for the last match was fixed before it was played: keep the look only if the whole margin is above 50%.

**Kept, for Master only. It is a small gain**, about 1 point in 100 from openings, and nothing that can be seen from level endings. Trickster searches as before: with the same positions he chose the same move in all 1,004 test positions.

Wins and sacrifices are still seen (note 06 warned that a selective search once hid them). In 1,004 positions, 40,000 positions each: 185 decided instead of 182; where both see the win, 6 times it is quicker and 9 times slower. With the look Trickster found the same number of sacrifices, traps, combinations and umbrellas, and 20 instead of 22 shots, but he chose another move in 128 positions. So he searches without it, and so does everybody but Master: they were all measured without.

Whoever wants it asks for it. Python: `search(..., look=True)`, which `makhos/play/styles.py` does for Master alone. The program: kind + 16 in a request. The browser: `look_first(1)`. Matches: `--look both` or `--look net` of `makhos.learn.fast`; without it they are played as before this note. A change from one kind of search to the other forgets what the earlier ones left.

## Best first

Breadth first is hopeless here: every ply multiplies the positions. These are the sensible forms, against plain alpha-beta with the same number of positions.

| Form | Pairs | Score |
|---|---|---|
| tree, leaves of 2,000 positions, best reply counts | 100 | 39.0% ± 4.1% |
| tree, leaves of 2,000, average counts (PUCT) | 100 | 33.8% ± 3.9% |
| tree, leaves of 5,000, best reply counts | 100 | 42.8% ± 4.6% |
| tree, leaves of 5,000, average counts (PUCT) | 100 | 32.3% ± 4.9% |
| only at the root: more depth for moves that look good or uncertain | 800 | **46.3% ± 1.4%** |

**Alpha-beta stays better, clearly.** Its cuts and its memory already are the smart part: it hardly looks at replies that cannot change the answer. Every leaf search starts again from a position that alpha-beta would have reached with a bound, and has to find an exact score. The larger the leaves, the closer the tree with the best reply comes to plain alpha-beta, from below. The settings were not tuned further; from here that would be a long way.

## Without gain

| Change | Pairs | Score |
|---|---|---|
| reductions that grow with depth and move number | 800 | 49.8% ± 1.3% |
| the same, also by history | 400 | 48.2% ± 2.0% |
| one more ply for a move that alone holds the score (singular) | 800 | 50.2% ± 1.3% |
| two killer moves for each ply | 400 | 47.8% ± 2.1% |
| history also remembers moves that failed | 400 | 49.1% ± 2.0% |

## Several cores

`makhos ... --threads=4`, `RustEngine(threads=4)`: the program starts helpers, all search the same position and share what they remember. The default is 1, with the same results and the same speed as before (30 positions, 0 different). They are processes, not threads, because the engine keeps its state in global variables. More than 1 is not repeatable exactly. For analysis, the book and Master on a PC, not for the bot.

**How much stronger it plays is not measured yet**: that needs a quiet PC and a match at equal wall time with 1, 2, 4 and 6.

## Mistakes on the way

- The first tree scored 20 to 26%. That was my mistake, not the idea: a move with only one reply examined was judged by that reply, so the move whose refutation had not been seen looked best; and the average form chose the best average, not the most visited move. Repaired, the tree with leaves of 2,000 went from 20% to 39%.
- The first helpers were waited for after every answer. On a busy PC that made a search of 1 ms take 180 ms. Now nobody waits: a late helper sees that its request is answered.
- With the compact 6-piece file loaded, every Trickster move forgot what his earlier searches had left. The table was switched off for him and on again after each move. Now it stays off until somebody else asks. The test plays a sequence of his moves with and without the file.
