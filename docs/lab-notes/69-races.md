# 69. Races to a king: does the search need help?

- **Question:** Is the usual search wrong more often in races to a king, and does searching the steps of racing men deeper help?
- **Answer:** No, twice. Among 3,000 races it plays a clearly worse move in 1.5%, among 3,000 other positions with as many pieces in 1.6%. Seven ways to search races deeper found the right move no more often; two made it clearly worse.
- **Status:** rejected; no match was played. The switch stays on branch `races-switch`. The code for it is not in this repository yet
- **Topic:** Engine
- **Code:** `docs/lab-notes/results/69-races/`
- **Search:** race, king, promotion, extension, reduction, free way, passed man, tempo, horizon, แข่งขึ้นฮอส, วิ่งเข้าฮอส

29 December 2026. ± is the 95% margin.

**Why.** [Note 67](67-another-description-of-a-position.md) looked at the 30 boards that our networks judge worst. Most look level and are races, decided by a new king about 12 half-moves later. If the usual search stops before that, it should look deeper there.

## The test set

- **Free way:** no enemy piece in the triangle that a man can reach on his way to the last row, one square wider on both sides.
- **Race:** each side has such a man, at most 6 steps from the last row. That is 8.0% of 45,861 quiet boards with 7 to 14 pieces from our training games: 19% with 7 pieces, 2.6% with 12.
- 3,000 races and 3,000 other boards, with the same numbers of pieces and as often a king. One board of a game, none of them seen by a network in training, none used in matches.
- **The judge:** v7.1 with 8,000,000 positions for each board, 160 times the usual 50,000, and a score for every move.
- **Wrong:** the move played has a winning chance at least 0.1 below the best one.

The judge is v7.1 itself with more time. What it never understands does not show here.

## Races are no harder

| Positions searched | v7.1: races | others | difference | `pair_third`: races | others | difference |
|---|---|---|---|---|---|---|
| 3,000 | 4.10% | 4.23% | -0.13 ± 1.01 | 3.63% | 3.67% | -0.03 ± 0.95 |
| 12,500 | 2.43% | 2.70% | -0.27 ± 0.80 | 2.40% | 2.63% | -0.23 ± 0.79 |
| **50,000** | **1.47%** | **1.63%** | -0.17 ± 0.63 | **1.60%** | **1.43%** | +0.17 ± 0.62 |
| 200,000 | 1.03% | 0.90% | +0.13 ± 0.50 | 0.93% | 0.77% | +0.17 ± 0.46 |

The network alone is not worse in races either: its winning chance is off by 0.163 there and 0.164 elsewhere (difference -0.001 ± 0.006). It is off by more than 0.4 on 5.1% of the races and 6.2% of the others.

**The boards that the network judges worst are not the ones where the search errs.** On the 338 boards where v7.1 alone is off by more than 0.4, the usual search played a good move every time. This answers the idea of note 67: such boards exist, but a wrong judgement of a board is not a wrong move.

## Seven ways to look deeper

Each behind a switch, off by default. Change against the usual search with v7.1 on the same boards, in points of percent of wrong moves; a minus is better:

| What | Races, 12,500 | Races, 50,000 | Others, 50,000 | Positions until the right move, races |
|---|---|---|---|---|
| the usual search | 2.43% | 1.47% | 1.63% | 8,769 |
| 1: steps of a free man are never searched less deep | -0.03 ± 0.34 | +0.10 ± 0.27 | -0.13 ± 0.18 | -120 ± 790 |
| 2: they are searched one half-move deeper, if at most 2 steps are left | +0.37 ± 0.62 | +0.33 ± 0.49 | -0.10 ± 0.40 | +710 ± 1,280 |
| 4: the same, however many are left | **+1.47 ± 0.71** | **+0.90 ± 0.56** | +0.23 ± 0.42 | +1,860 ± 1,620 |
| 8: nothing is searched less deep while the other side has a free man within 2 steps | +0.20 ± 0.54 | +0.27 ± 0.41 | -0.03 ± 0.33 | +680 ± 1,350 |
| 16: a line does not end where a man can become a king at once | **+0.90 ± 0.56** | **+0.50 ± 0.47** | +0.10 ± 0.34 | +1,990 ± 1,410 |
| 32: one half-move deeper only for the step to the last row but one | -0.23 ± 0.44 | +0.17 ± 0.36 | +0.03 ± 0.35 | +100 ± 1,070 |
| 64: in a race the other moves are searched one half-move less deep, steps of free men in full | +0.07 ± 0.48 | +0.07 ± 0.40 | -0.07 ± 0.13 | +150 ± 1,190 |

- "Until the right move" is the first of seven sizes from 3,000 to 200,000 positions from which on the move stays good; never counts as 400,000.
- With 8 the moves are not clearly worse, but the score is: off by 1.0 ± 0.2 points more in races.
- 32 brings the score a little closer to the judge on other positions (0.20 ± 0.14 points at 50,000), but not in races, and no better moves.
- The two best, 32 and 64, were repeated with `pair_third`: races at 50,000 -0.10 ± 0.35 and -0.13 ± 0.33. One of these many shares of wrong moves is beyond its margin (64 on other positions at 12,500: -0.23 ± 0.17). With so many, that happens by chance, and at 50,000 it is gone.
- 1 and 32 added together were tried on 2,000 of the boards: nothing.
- The time for as many positions changed by -5 to +8%. The PC was very busy that night, so these times are rough. No decision rests on them.

**Why it does not help (my reading).** A deeper look at one kind of move is paid with less depth everywhere else: with 2 and 4 the search ended 3.5 to 5 half-moves earlier in races. The usual search already never cuts steps to the last two rows, and 50,000 positions reach about 12 half-moves, as far as these races last.

## A count instead of the network

In a **pure** race no man can meet an enemy any more, so one could count who is first. But only 3 of 3,000 races were pure (no kings, every man free). The usual search was right on all three. And after the new kings the game goes on, so the count would not be exact. Not built.

## Mistakes on the way

- The first comparison said that races are a little harder (1.50% against 1.20%). The other boards had been stored in order of their number of pieces and only the first 2,000 were judged, so they had fewer pieces. With all 3,000 the difference is gone.
- Switch 16 first gave no move at all on some boards: a search with a narrow window began again at depth 0 and never ended. Repaired before the numbers above.
- Switch 4 found no move in time on 24 of 3,000 races, because lines of steps grew too long. These count as wrong. That is a fault of the idea, so it was left.

## What this means

Not a single way gained clearly on races, so no match was played. A better search does not come from races. What is left of wrong moves (1.5% at 50,000 positions) is spread evenly, and four times as many positions remove only a third to a half of it.

The scripts and all numbers are in `results/69-races/`. Order: `sets`, `judge`, `join` (it joins two parts of the judge's work and shuffles the boards), `exam`, `sum`, `alone`. They expect the engines and the training games in our own folders.
