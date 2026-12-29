# 64. The network sees patterns: three squares in a row

- **Question:** Does the network play better if it sees groups of squares, not only single pieces, and has a cleverer shape?
- **Answer:** Yes. With three squares in a row, products of neurons and a third layer it beats v7.1 at equal time. The best so far, 2,048 wide and with a long training: 54.9% ± 0.8 from random openings, 52.3% ± 0.7 from level ones. That is not the leap that v8 must be (55% in both).
- **Status:** paused on 29 December 2026 on branch `v8-design`; nothing in use. How to go on: the plan for v8 (not public). The code for it is not in this repository yet
- **Topic:** Network and training
- **Code:** `makhos/learn/lab.py`, `patterns.py`, `mistakes.py`, "Patterns" in `engine/src/network.rs`, `tests/test_patterns.py`
- **Search:** v8, patterns, threats, three in a row, lines, new inputs, folding, noise, twin, second ruler, เครือข่ายใหม่, กลุ่มหมาก

28 December 2026. ± is the 95% margin. The first-layer inputs were 128 facts: "this kind of piece on this square". The strongest chess and draughts programs also look at pairs or patterns: [Stockfish 18](https://stockfishchess.org/blog/2026/stockfish-18/) at which piece attacks which, [Stockfish 19](https://stockfishchess.org/blog/2026/stockfish-19/) at pairs of pawns, [Scan](https://github.com/rhalbersma/scan) (10x10 draughts) at blocks of 12 squares. People see groups too ([note 44](44-groups-of-pieces.md)). Only the ideas were used, no code and no weights.

## First the noise

| Same recipe, two random starts | Error | Match |
|---|---|---|
| 2 billion boards | .1446 and .1449 | 50.30% ± 0.45 (8,004 games) |
| 1.2 billion boards (the bench) | .1462 and .1456 | not played |

Error: against a search of 50,000 positions, on 110,589 boards that are never trained on. In the bench the squared error of two equal recipes differs by 0.85%; less than that means nothing.

## What twice the search is worth

v7.1 against itself with 50,000 positions a move. All openings of this table are used for choosing, never for the final proof.

| Positions | Level openings | Of the decided games | Random openings |
|---|---|---|---|
| 1.5 times | 51.67% ± 0.61 | 53.1% | |
| 2 times | 52.65% ± 0.64 | 55.0% | |
| 4 times | 54.31% ± 0.94 | 58.3% | 58.94% ± 1.38 |
| 8 times | 57.05% ± 1.05 | 62.8% | |

About half of the games from level openings are draws. So 55% from level openings, the bar for the name v8, is more than four times the search is worth, and a slower but smarter network pays little for its slowness.

## The bench

All with 1.2 billion boards shown, 1,024 wide, the same boards. Rows: how many rows of weights the engine adds for a step of the search, besides the 3.3 for the pieces.

| Inputs | Error | Squared error | Rows |
|---|---|---|---|
| pieces only | .1462, .1456 | 0 | 0 |
| pairs of neighbours on a diagonal | .1429 | -4.4% ± 1.0 | 1.6 |
| **three in a row on a diagonal** | .1389 | **-9.7%** ± 1.0 | 4.2 |
| the same, lean (below) | .1385 | -0.7% ± 1.0 more | 4.2 |
| four in a row | .1384 | -0.2% ± 1.1 against lean | 5.8 |
| all 2x2 blocks and diamonds | .1395 | -8.9% ± 1.1 | 9.3 |
| 2x2 tiles, 8 places | .1409 | about -7% | 1.6 |
| pieces only, but half the neurons see the board from the other side | .1467 | none | 0 |

Three in a row says what can be taken: a piece, a piece of the other side, and what stands behind it. A fourth square adds nothing that can be shown.

**Folding.** A line with one piece says nothing that the piece alone does not say. So its weights are added to those of the piece, exactly, and the line has a row of zeros. That leaves 4.2 rows instead of 18.7. *Lean* leaves these lines out of the training from the start and keeps every weight of a line below 1.98, so that it fits one byte.

## Shape

On top of lean lines; squared error against products, 1,024 wide (.1374). Speed against v7.1.

| Shape | Error | Squared error | Speed |
|---|---|---|---|
| clamped neurons, as before | .1385 | +1.5% ± 1.1 | 0.82 |
| **products**: neuron j times neuron j + half the width | .1374 | 0 | 0.88 |
| a third layer of 32 behind 32 outputs, without products | .1370 | -0.7% ± 1.1 | |
| products and a third layer | .1354 | **-3.0%** ± 1.0 | 0.85 |
| products, 2,048 wide | .1338 | **-5.2%** ± 1.1 | 0.67 |
| products, a third layer, 2,048 wide | .1323 | -7.4% | 0.64 |
| products, men and kings apart in the lines | .1366 | -1.2% ± 1.1 | |

Products make the second layer half as large, so they are faster *and* better.

## Speed

| | Positions a second, against the same engine without patterns |
|---|---|
| first version | 0.70 |
| number of each pattern kept with the sums, not worked out anew | 0.78 |
| weights in one byte | no gain |
| no branches | 0.88; networks without patterns also gain 3% |
| build with a profile, for this PC | 0.84 (the others gain more from it) |

My guess that the processor waits for memory was wrong: halving the weights brought nothing. Finding out *which* rows change took longer than adding them, because the processor cannot foresee which squares are empty.

## Matches, both sides trained alike

| Three in a row against pieces only | Openings | Result | Of the decided games |
|---|---|---|---|
| equal positions | random | 54.55% ± 0.94 | 58.3% |
| equal time, first version (35,000 against 50,000) | random | 52.71% ± 0.82 | 54.9% |
| the same | level | 50.97% ± 0.63 | 51.8% |
| lean, equal time (42,000 against 50,000) | random | **53.72% ± 0.79** | 56.8% |
| the same | level | **51.87% ± 0.63** | 53.4% |

**Against v7.1**, which was trained four times as long. Equal time, 4,002 games each, all from the same openings:

| Design | Nodes against 50,000 | Random openings | Decided games | Level openings | Decided games |
|---|---|---|---|---|---|
| products | 44,000 | 52.50% ± 0.80 | 54.5% | 50.94% ± 0.64 | 51.7% |
| products, third layer | 42,300 | 53.29% ± 0.78 | 56.2% | 50.74% ± 0.64 | 51.4% |
| products, 2,048 wide | 33,500 | 53.42% ± 0.79 | 56.4% | 51.22% ± 0.64 | 52.3% |
| products, third layer, 2,048 wide | 31,900 | **53.53%** ± 0.82 | 56.5% | **51.01%** ± 0.64 | 51.9% |

These four cannot be told apart. The larger networks see more, and pay for it with their time.

## Longer training, and boards learned by heart

The design with products, a third layer and 2,048 neurons, shown 5 billion boards instead of 1.2 billion. All boards are from the same 94.6 million, so each was shown about 54 times instead of 13. The last three columns are the loss above the least possible, on 400,000 boards each.

| Network | Error | On learned boards | On held-out boards | Gap |
|---|---|---|---|---|
| pieces only, short (the design of v7.1) | .1462 | .0752 | .0757 | .0006 |
| products, third layer, short | .1354 | .0626 | .0661 | .0035 |
| the same, 2,048 wide, short | .1323 | .0574 | .0644 | .0069 |
| the same, 2,048 wide, **long** | .1333 | .0544 | .0659 | .0116 |

The old design was too small to learn boards by heart; the new ones are not. By these numbers the long training made the network worse. **The games say something else.** 4,002 games each, all with the same program:

| | Nodes | Random openings | Decided games | Level openings | Decided games |
|---|---|---|---|---|---|
| long against short | equal | **51.21% ± 0.75** | 52.3% | 50.17% ± 0.61 | 50.3% |
| short against v7.1 | 36,500 / 50,000 | 54.72% ± 0.79 | 58.7% | 51.36% ± 0.64 | 52.5% |
| long against v7.1 | 36,500 / 50,000 | **54.91% ± 0.81** | 59.2% | **52.34% ± 0.65** | 54.4% |

So the long training is a little better in play, clearly only from random openings. The error on held-out boards orders designs that differ much, but it did not predict this pair. Close candidates need a match. Why it failed here is not known; a guess is that a search from usual openings meets many boards that were learned.

**A faster engine** (note 65) seems to have helped more than four times the training: with its first step the 2,048 wide network went from 0.64 to 0.73 of the speed of v7.1. This section uses that program, the table before it an older one, so the two tables must not be compared line by line.

A weight of the third layer became too large for the file of the engine after the long training. Such a neuron is now made smaller and its output larger by the same factor, which changes nothing but the rounding.

## More boards, and stronger decay

| Design, short training | Boards | Error | Squared error |
|---|---|---|---|
| products, third layer | all, 92 million | .1354 | 0 |
| the same | a third | .1446 | +14.2% ± 1.4 |
| the same, 2,048 wide | all | .1323 | 0 |
| the same, 2,048 wide | a third | .1470 | **+23.5%** ± 1.7 |
| the same, 2,048 wide, **decay of the weights 0.01** instead of 0.0001 | all | .1296 | **-4.0%** ± 1.1 |
| the same, a tenth of the patterns left out at random | all | .1325 | +0.4% ± 1.1 |
| products, third layer, **all weights below 1.98**, so that they fit one byte | all | .1354 | +0.1% ± 0.8 |

On the larger pool (169 million boards, [note 68](68-the-board-as-shapes.md)) a decay of 0.03 was better again than 0.01: error .1261 against .1276, and at equal positions 50.86% ± 0.77 from random and 50.39% ± 0.55 from level openings, mean 50.6% ± 0.5. The first step, from 0.0001 to 0.01, had shown nothing sure in play: 49.78% ± 0.77 and 50.81% ± 0.60.

**Narrow or wide?** At equal time, short trainings on the first pool, 1,024 wide (47,500 positions) against 2,048 wide (35,500): 49.39% ± 0.78 and 50.30% ± 0.61. Level, and level again on the larger pool. 1,024 wide against v7.1 with the faster engine: 53.33% ± 0.79 and 51.31% ± 0.62.

More boards helped in play up to here: 2,048 wide with all boards against a third of them, equal positions, 52.53% ± 0.80 from random and 52.23% ± 0.62 from level openings. Almost twice as many again, 169 million, brought nothing more ([note 68](68-the-board-as-shapes.md)). The average of the weights over the last fifth of a training, measured on each of these fits, never gained more than 1%, mostly nothing.

**What equal time means.** The number of positions was set by the speed on early boards. Over whole games the new networks are faster: 0.98 of v7.1 instead of 0.94 (1,024 wide), 0.79 instead of 0.73 (2,048 wide). So in the matches above they got a little too little. Since 29 December the match adds up the time that both sides really use.

## What did not help

- **Training on the leaves of the search.** The search asks the network at quiet positions, often after bad moves; the training boards come from games. Measured first: every network is *less* wrong on 1,500 such leaves (.126 to .148) than on 900 boards of games (.179 to .187; judge: v7.1 with 1,000,000 positions). There is no hole to fill.
- **Remembering more scores** (2^16 to 2^20 instead of 2^14): 3 to 14% slower, because each look waits for memory.
- **Four squares in a row, tiles beside lines, a view from the other side**: nothing that can be shown.

## A second ruler, and its trap

`mistakes.py` takes positions of v7.1's own games that were never trained on, and finds those where a search 64 times as long says that its move is clearly worse. It is wrong like that in 1.07% of the positions (161 of 15,000).

The trap: **a network trained with the same recipe puts about half of them right**, because many choices are close to a toss of a coin. Without twins every network would look like a leap. With the larger set, 421 mistakes in 39,773 positions, each network with equal time:

| | Puts right | New clear mistakes among 3,000 |
|---|---|---|
| two twins of v7.1's recipe | 47.7%, 51.1% (each ± 4.8) | 1.0%, 1.0% |
| products | 51.8% | 0.7% |
| products, third layer | 54.2% | 0.6% |
| products, 2,048 wide | 55.8% | 1.1% |

The order is the same as in the matches, but the differences are within the margins.
