# 68. The board as shapes instead of pieces

- **Question:** Is a network faster, or better, if it sees the board as shapes, as strong players do, and not piece by piece?
- **Answer:** Better, yes, by a small step. Three in a row *and* shapes beat three in a row alone at equal time: 51.9% ± 0.8 from random openings, 50.8% ± 0.6 from level ones. Shapes alone are not shown to be better than three in a row, and they learn rare boards by heart.
- **Status:** tested 28 and 29 December 2026 with short trainings; a long one is finished, but not yet matched. The code for it is not in this repository yet
- **Topic:** Network and training
- **Code:** `makhos/learn/shapes.py`, `makhos/learn/lab.py` (`--shapes`), `tests/test_shapes.py`, `results/68-count-shapes.py`
- **Search:** shapes, structure, groups of pieces, first layer, inputs, รูปหมาก, กลุ่มหมาก

28 December 2026

**The owner's idea.** "We look at it as piece by piece but for me I look at the board as shapes and structure which might make the model faster?" It continues the idea of groups of pieces ([note 44](44-groups-of-pieces.md)).

**What a shape is here.** Pieces that touch each other on a diagonal, with their squares and kinds (man or king, ours or theirs). A piece that touches nobody is a shape of its own.

## The count

60,000 boards of our training games, 9.4 pieces a board:

| | Each side alone | Both sides together |
|---|---|---|
| Shapes a board | 7.0 | 6.2 |
| Pieces in a shape | 1.4 | 1.5 |
| Shapes gone and new after a quiet move of a man | **2.7** | 3.3 |
| Different shapes for 90% of all uses | **192** | 358 |
| Different shapes for 99% | 1,336 | 8,998 |
| Shapes never seen in 30,000 other boards | 0.6% | 3.0% |

For comparison: whole diagonals change 6 after such a move, and 3,904 contents are needed for 99% ([note 66](66-papers-on-faster-networks.md)). Today's network adds 4.2 wide and 6.3 narrow rows for each evaluated position.

So the network would have fewer rows to swap, and the common ones are few enough for fast memory.

## What speaks against it

- **A shape of one side does not know what stands beside it.** "Mine, theirs, and nothing behind" decides a capture. In a shape of both sides this is contained: a square next to it that is not part of it is empty or off the board, or it would belong to it (tested on 500 boards). An earlier version of this note said that shapes lose it; that was wrong for this form.
- What two-sided shapes do miss is a gap: piece, empty, piece.
- The two-sided form has many rare shapes. On 8 million boards, shapes of two pieces or more: 316,960 kinds, the 8,192 commonest are 92.6% of the uses. For one side: 22,831 kinds and 99.7%.
- Our shapes are small: many pieces stand alone. Then a shape is no more than a piece.
- Captures change more than quiet moves; they are not in the count.
- Finding the shapes after each move costs time, too. Not measured.
- Boards of games were counted, not positions inside a search.

## The test

The short training of note 64, all with products and a third layer. A rare shape is only the sum of its pieces, so every board has a value.

1. shapes of both sides, the 8,192 commonest
2. shapes of each side, the 8,192 commonest
3. shapes of both sides, 60,000
4. three in a row and shapes of both sides: do shapes add anything?
5. pieces only, as the control

First the error, then the real speed, then matches at equal time.

## Result: the error

Against a search of 50,000 positions, on boards that were never trained on. Gap: loss on such boards minus loss on learned boards; a large gap means learned by heart.

| Inputs | Error | Squared error | Gap |
|---|---|---|---|
| pieces only | .1413 | +9.0% ± 1.2 | .0010 |
| **three in a row** (note 64) | .1354 | 0 | .0035 |
| shapes of both sides, 8,192 rows | .1385 | +4.7% ± 1.3 | .0102 |
| shapes of each side, 8,192 rows | .1381 | +4.1% ± 1.2 | .0074 |
| shapes of both sides, 60,000 rows | .1375 | +3.2% ± 1.3 | .0159 |
| three in a row and shapes of both sides, 8,192 rows | .1347 | -0.9% ± 1.2 | .0110 |

The gap of three in a row is measured on other boards of the same pool (note 64). By this table shapes see half to two thirds of what three in a row see, and add nothing to them.

## Result: the games

Against three in a row, 4,002 games each, openings used for choosing. The first four with 20,000 positions a move for both and a slow engine that works the shapes out anew each time.

| | Random openings | Decided games | Level openings | Decided games | Mean |
|---|---|---|---|---|---|
| shapes of both sides, 60,000 rows | 52.23% ± 0.81 | 54.0% | 51.45% ± 0.69 | 52.7% | 51.8% |
| three in a row and shapes, 8,192 rows | 52.37% ± 0.82 | 54.4% | 51.26% ± 0.67 | 52.3% | 51.8% |
| shapes of both sides, 8,192 rows | 51.14% ± 0.83 | 52.1% | 50.22% ± 0.69 | 50.4% | 50.7% |
| shapes of each side, 8,192 rows | 51.10% ± 0.83 | 52.0% | 50.06% ± 0.67 | 50.1% | 50.6% |
| **three in a row and shapes, equal time** (42,100 against 47,500) | **51.88% ± 0.78** | 53.6% | **50.76% ± 0.62** | 51.4% | 51.3% |

The games say more for shapes than the error does. Why is not known. Boards learned by heart are probably not the reason: of 1,500 boards from inside searches only 4.5% were in the training boards.

For the match at equal time the speed helper built a fast engine: rows of single bytes (87% of the weights of the shapes are rounded for it), 0.88 of the speed of three in a row alone on this PC. The time really used in the match was 1.01 and 0.99 of the other side.

## On almost twice as many boards

In the night the pool of training boards grew from 94.6 to 173.8 million different boards; 92 and 169 million of them are learned. The new ones come from more games of the same kind, with searches of 5,000 positions. All with a short training and a decay of 0.01.

| | Error | Boards |
|---|---|---|
| 1,024 wide | .1315 (before .1354) | 169 million |
| 2,048 wide | .1276 (before .1296) | 169 million |
| three in a row and shapes, 1,024 wide | .1294 | 169 million |
| 2,048 wide, decay 0.03 | .1261 | 169 million |

The errors before were measured on slightly other boards. **The networks do not play better for it.** Equal positions, 4,002 games each:

| More boards against fewer | Random openings | Level openings | Mean |
|---|---|---|---|
| 1,024 wide (the old one also had the weaker decay) | 50.07% ± 0.80 | 50.32% ± 0.60 | 50.2% |
| 2,048 wide | 50.02% ± 0.78 | **49.08% ± 0.58** | 49.6% |

Earlier the step from a third of the boards to all of them (31 to 92 million) had helped: 52.5% and 52.2% ([note 64](64-patterns-in-the-network.md)). So more games of this kind are no longer the way. A guess, not tested yet: the scores of such short searches are now the limit, and deeper scores for the same boards may help.

What the shapes add stays: three in a row and shapes against three in a row, both on the larger pool, equal positions, 52.91% ± 0.83 from random and 50.67% ± 0.63 from level openings, mean 51.8% as before.

**The two widths at equal time** on the larger pool: 1,024 against 2,048 wide 50.12% ± 0.79 and 50.25% ± 0.56 with 0.95 and 0.98 of its time. Level.

**Engine and bench.** The network in the engine differs from the bench by up to 3 hundredths of a man for the shapes on the larger pool. That is the rounding to whole numbers, which all our networks have (three in a row alone: up to 5.3 on 6,000 boards, 0.9 on average). Against the rounded network the engine is exact: at most 0.5 on 253 boards.

## The long training: finished, not yet played

`long_4`: three in a row and shapes, 1,024 wide, 5 billion boards shown from the larger pool (each about 30 times), decay 0.01.

| | Error | Squared error against the short training | Loss on learned / unseen boards |
|---|---|---|---|
| short | .1294 | 0 | .2480 / .2518 |
| **long** | .1264 | **-4.6%** ± 1.0 | .2440 / .2500 |

It is ready for a match: the engine is exact against the rounded network (at most 0.5 on 253 boards), the fast engine gives the same move, score, depth and count as the slow one with the same rounded rows on 300 of 300 boards, with AVX-512, AVX2 and plain code, and v7.1 plays in it as in the usual engine (200 of 200). The single bytes for the shapes change something: another move on 14 of 300 boards against the slow engine without that rounding. **It has not played against v7.1 yet**, and the error has misled us before. How to go on: the plan for v8 (not public).

## A match that was wrong

The first match gave 61% and 55%. The engine recognised the network of the shapes by the first 64 bytes of its file. These are the weights of a man on the last row, which never stands there, so they are never trained and were the same in both networks: the shapes were added to the opponent too, and spoiled it. Both sides used the same time, although one of them should have been slow; that gave it away. Since then a sum over the whole file decides, and it is tested that the opponent plays as in the usual engine (200 of 200 boards).

## Not checked

- The speed of shapes without three in a row in a proper engine.
- The browser and other processors. 60,000 rows would be about 60 MB, too much for the browser.
- Openings that were not used for choosing.
