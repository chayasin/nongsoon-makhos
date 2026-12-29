# Tried and rejected

What did not get in, by how much, and why. ± is the 95% margin. 50% in a match means "no difference".

## Speed

| Idea | Result | Why dropped | Note |
|---|---|---|---|
| **One cache shared by all engines** | 43.3 against 42.1 million positions an hour with 12 engines, 3% at best; with the larger table 4.36 against 4.45, slower | A stored score does not know about repetitions, and it may come from another game. That risk for 3%, inside the noise of a busy PC | [56](56-the-same-moves-faster.md) |
| Table kept from one game to the next | 4.51 against 4.45 million an hour | No gain that can be told from noise | not public |
| Remembering network scores inside one search | 21% repeat, 0 to 4% faster | Looking up cost as much as it saved. (The Rust engine has a cheaper one that is in use) | [18](18-bigger-network-and-teacher.md) part 5 |
| Large pages, other table sizes, groups of four in the table, other orders of moves | nothing reaches 5% at 50,000 positions | Not worth the code. For very long searches a bigger table does save 16 to 23% of the positions | [56](56-the-same-moves-faster.md) |
| 12 instead of 10 engines at once | 3% more | Leaves nothing of the PC for other work | [56](56-the-same-moves-faster.md) |
| **Finished rows for diagonals or pieces of them** in the first layer | 28 to 30 KB to read for each evaluation, now 29.5 | Fewer rows, but wider and from slower memory. Counted, not built | [65](65-a-large-network-faster.md) |
| New minus old of a diagonal in one row | 17.5 KB instead of 29.5, but 233,332 different rows | A store of 1,024 rows holds half of what is asked for. Counted, not built | [65](65-a-large-network-faster.md) |
| **Lazy evaluation**: far from the window the network is not asked | At equal time v7.1 49.74% ± 0.49 (2 men away) and 50.23% ± 0.50 (3 men); 2,048 wide 50.12% ± 0.45 and 50.37% ± 0.44 | 1.15 to 1.3 times as fast in games, but its wrong answers seem to eat most of that: 15% more positions alone bring 50.78% ± 0.44. On branch `lazy` | [65](65-a-large-network-faster.md) |
| Another order of the neurons, so that zeros stand together | 6 to 8% less second layer, about 1% of all | Too little. Counted, not built | [65](65-a-large-network-faster.md) |
| 64 kept positions instead of 32; all rows in two bytes; fetching the table only from depth 1 on | 1.009 ± 0.03 and about 0.96 with AVX2; 0.92; 0.951 ± 0.017 | No gain or slower | [65](65-a-large-network-faster.md) |

## Search

| Idea | Result | Why dropped | Note |
|---|---|---|---|
| Best-first search at the root | 46.3% ± 1.4 | Clearly weaker | [36](36-smarter-search.md) |
| Best-first search as a tree | 32 to 43% (± 4 to 5) | Throws away what alpha-beta remembers | [36](36-smarter-search.md) |
| Reductions that grow with depth; singular moves; killer moves; history of failures | 49.8 ± 1.3, 50.2 ± 1.3, 47.8 ± 2.1, 49.1 ± 2.0% | No gain | [36](36-smarter-search.md) |
| Never reduce sacrifices in the search | 51.3% instead of 56.8% | Costs the whole gain of the reductions | [06](06-deep-search.md) |
| MCTS with the first networks | 1.2% against alpha-beta | Far weaker | [06](06-deep-search.md) |
| **Races to a king searched deeper**, seven ways; a line does not end before a new king | wrong moves in races at 50,000 positions: 1.47%, with them +0.07 to +0.90 points, none clearly better | Races are no harder than other positions (1.47 against 1.63%). No match played. On branch `races-switch` | [69](69-races.md) |

## Network and training

| Idea | Result | Why dropped | Note |
|---|---|---|---|
| Round 5 | 54.3%, then 49.8% | The second match decides | [08](08-network-evaluation.md) |
| Round 4, more data of the same kind | 48.6% ± 3.0 | Taught nothing new | [08](08-network-evaluation.md) |
| 256 wide, on the old engine | 56.7% per position, 47.1% per second | Too slow then | [08](08-network-evaluation.md) |
| Round 8, games from blind spots | 49.8% twice | The labels come from the engine that has the blind spot | [16](16-kinging-races.md) |
| 512 taught by a large network | 51.7% and 50.4% ± 1.6 at equal time | The second lead is inside its margin | [18](18-bigger-network-and-teacher.md) |
| A network for 5 to 11 pieces only | same error | Specialising added nothing | [13](13-mid-late-game.md) |
| Thinking on where the score is unsure | same error as a fixed length, or worse | No gain | not public |
| Scores from the network on the graphics card | worse than a search of 1,000 positions | Too bad as a teacher | not public |
| Best move saved to help a later search | +0.2% ± 0.5 positions | No gain for the search; saved for other programs | not public |
| An opponent trained to beat Master, to find his weak points | 9 in 40 minutes; lost games of self-play 53 | The cheap way finds more | not public |
| **Almost twice as many boards** from the same kind of games (92 to 169 million) | 1,024 wide 50.2% ± 0.5, 2,048 wide 49.6% ± 0.5 at equal positions | Better error, no better play. A third of the boards was too few, though: 47.6% | [68](68-the-board-as-shapes.md) |
| Shapes (pieces that touch) *instead of* three in a row | 50.7% ± 0.5 (both sides), 50.6% ± 0.5 (each side) at equal positions, 8,192 rows | Nothing sure, and many rare boards are learned by heart. Beside three in a row they do help | [68](68-the-board-as-shapes.md) |
| A tenth of the patterns left out at random in training; the average of the weights over the last fifth | squared error +0.4% ± 1.1; mostly 0 | No gain | [64](64-patterns-in-the-network.md) |
| Stronger decay of the weights, 0.01 | squared error -4.0% ± 1.1, but 50.3% ± 0.5 at equal positions | Costs nothing, so it is kept, but it is no gain in play | [64](64-patterns-in-the-network.md) |

## Trickster and beauty

Four ideas were measured with opponents modelled on games of people. Neither the models nor those notes are part of the public version, so here only the results in short:
aiming for openings that breed tricks brought none (-0.06 ± 0.10 a game) and cost points; choosing traps by a model of what people overlook brought none, in four versions;
a masterpiece at any price is played once in 45 games and costs next to nothing, but brings no *more* real tricks (-0.001 ± 0.009); always playing the move that is hardest to answer differs from Master in one turn of 14.

| Idea | Result (tricks a game) | Why dropped | Note |
|---|---|---|---|
| Build groups of pieces that hold a trick | 0.002 ± 0.016 | The gain of 0.020 was only on the games it was chosen on | [47](47-building-groups.md) |
| Look for sacrifices along best play | +0.003 ± 0.052, over twice the time | They are missing, not overlooked | [52](52-real-sacrifices.md), [53](53-why-real-tricks-are-rare.md) |
| Every allowed เซ่น | -4.1 ± 1.4 points | Limited to nearly free ones | [10](10-fun-styles.md) |

## Endgame tables

| Idea | Result | Why dropped | Note |
|---|---|---|---|
| The 5-piece table without distances | 4.9 MB, but very long wins are missed | 18.2 MB loses nothing | [19](19-small-endgame-table.md) |
