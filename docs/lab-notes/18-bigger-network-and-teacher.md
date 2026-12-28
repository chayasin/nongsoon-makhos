# 18. A bigger network, a faster engine and a teacher

- **Question:** Can a 512-wide network be fast enough, and can a big one teach it?
- **Answer:** Yes: `net_v6` won 54.3% twice at equal time. Taught ones won only 51.7% and 50.4%.
- **Status:** in use: `net_v6`; the taught networks were rejected
- **Topic:** Network and training
- **Code:** `makhos/learn/teacher.py`, `two_teachers.py`, `makhos/measure/keep_cache.py`
- **Search:** net_v6, teacher, distillation, cache kept between moves, round 9, ครูสอน

**Question.** Round 8 ([note 17](17-output-signs.md)) showed that a 512-wide network plays better per position but loses it all to the clock. Can it be made
fast enough, and can a much bigger network teach it more?

## 1. Faster evaluation, same scores

The first layer adds up to 16 rows of the weight matrix, one per piece. Three changes in `evaluate` (`makhos/engine/alphabeta.py`):

1. add four rows per sweep over the sums instead of one, so the sums are read and written a quarter as often;
2. clip all sums to 0..1 in one sweep of their own, which the compiler can turn into vector instructions;
3. store the second layer as 16 rows, so each output is one dot product over memory in order.

| Width | Before | After | |
|---|---|---|---|
| 192 | 469,000 positions/s | 604,000 | +29% |
| 512 | 340,000 | 541,000 | +59% |

Move, score and depth were identical on 16 of 16 positions (`tests/test_fast_evaluation.py` compares the scores). The wide network gains more because more of its time was in these loops.

## 2. 512 against `net_v5` (192)

800 opening pairs per match, 10,000 positions per move for `net_v5`.

| | Match 1 | Match 2 |
|---|---|---|
| Equal positions | 55.2% ± 1.7 | 55.1% ± 1.7 |
| **Equal time** | **54.3% ± 1.6** | **54.3% ± 1.7** |

Before the speed-up, equal time gave 49.9%. Nothing about the network changed, only the loops around it.

## 3. A teacher

The labels so far came from a quick search (0.7) and the result of the game (0.3). Both are noisy. A teacher is a network too slow to play with, trained on the same
positions, whose smooth answers become the labels. `makhos/learn/teacher.py`: the board as 8x8 with five planes, 8 residual blocks of 96 channels, 1.4 million weights,
two outputs (search score and result). One evaluation costs about 90 million multiplications, against 14,000 for the 512.

The small network then learns `0.75 * teacher + 0.25 * the old label`. All numbers below are from games no network was trained on, against the *old* labels:

| Network | Error against search | Outcome loss |
|---|---|---|
| `net_v5` (192) | 0.1274 | 0.4019 |
| 192, taught | 0.1259 | |
| 512 | 0.1191 | 0.3980 |
| 512, twice the epochs | 0.1186 | |
| 512, taught | 0.1181 | 0.3956 |
| Teacher, 30 minutes | 0.1023 | 0.3880 |

- The 192 gains nothing: it is limited by its size, not by its labels.
- The 512 gains little in error, more in predicting results. A difference of 0.002 to 0.004 there has been worth a few percent in matches.
- The second teacher (90 minutes) was started from zero because the script could not continue from a file. That is `--start` now.

Taught 512 against the untaught 512, same conditions as above:

| | Match 1 | Match 2 |
|---|---|---|
| Equal positions | 51.2% ± 1.6 | 53.0% ± 1.6 |
| **Equal time** | **51.7% ± 1.6** | **50.4% ± 1.6** |

**Decision.** The untaught 512 beat `net_v5` twice and becomes `net_v6`. The taught one was ahead in both matches, but at equal time the second
lead is well inside its margin, so it does not replace it. It is kept as `data/taught_512.npz`.

## 4. Two teachers, and the next 512

The second teacher trained for 90 minutes from its own random start. Averaging the answers of both is better than either. The share was chosen on one half of the held-out games and is judged here on the other half (441,234 positions,
round 9 included, so the numbers cannot be compared with the table above):

| Labels from | Error against search | Outcome loss |
|---|---|---|
| First teacher, 30 minutes | 0.1041 | 0.3848 |
| Second teacher, 90 minutes | 0.0980 | 0.3832 |
| Half and half | 0.0963 | 0.3805 |
| **65% second, 35% first** | **0.0958** | **0.3805** |
| A share for each number of pieces | 0.0958 | 0.3805 |

- In predicting results, adding the weaker teacher helped more than going from 30 to 90 minutes: networks trained separately make different mistakes, and part of them cancel out.
- A separate share per number of pieces gains nothing, so neither teacher is a specialist.
- The second teacher had nearly stopped improving (0.0984 at 90% of its time, 0.0975 at the end). More time on the same games will bring little.
- They differ by more than 0.13 winning chance on 5% of positions. The 2% where they differ most are 208,222 different positions, kept for a deep search.

A 512 taught by this mixture on all games, round 9 included, on all 884,293 held-out positions:

| | Error against search | Outcome loss |
|---|---|---|
| `net_v6` | 0.1213 | 0.3947 |
| **Next 512** (one start) | **0.1195** | **0.3927** |

Better on paper by about as much as the taught network above, which was not enough in matches. **It has not played yet.**

## 5. Two caches

- **Keeping the search table between moves:** 15% fewer positions to reach depth 12 (134 moves of 14 games). `choose(..., keep=True)`; it is dropped after four quiet half-moves,
  because stored scores do not know about repetitions. Master with it against Master without, 50,000 positions per move: **53.9% ± 3.0%** (400 games) and
  **53.0% ± 2.8%** (440 games), at 8% less time per move. The web app does not use it: several visitors share one engine there.
- **Remembering network outputs inside one search:** 21% of evaluations repeat, but looking them up costs as much as it saves (0% faster at 192, 4% at 512). Not adopted.

## 6. Round 9

Error by number of pieces showed the weakest part at 11-12 pieces (0.147), so round 9 starts games from 10 to 13 pieces, played by the 512 at 20,000 positions per move:
81,187 games, 1,527,120 positions. The next 512 above is the first to learn from them.

## 7. What is "rare"?

58% of the positions in a new batch had never occurred among 10.5 million older ones, so "never seen" says little. More useful: positions where two separately
trained teachers disagree. Only one of them can be right, and a deep search can say which.

## Commands

```
python -m makhos.learn.teacher --minutes 90 --out data/teacher_long.pt
python -m makhos.learn.teacher --minutes 90 --rate 1e-3 --start data/teacher_long.pt --out data/teacher_next.pt
python -m makhos.learn.two_teachers
python -m makhos.learn.nnue fit --hidden 512 --tries 1 --teacher data/teacher_long.pt data/teacher.pt --mix 0.65 --out data/next_512.npz
```
