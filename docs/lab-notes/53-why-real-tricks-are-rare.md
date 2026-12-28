# 53. Why real tricks are rare

- **Question:** Are real tricks missing, or does he miss them?
- **Answer:** Missing: 0.132 ± 0.028 a game are there and he plays 0.095 of them. Neither the opening nor his first move brings more.
- **Status:** explains why; nothing to switch on
- **Topic:** Trickster and beauty
- **Code:** `makhos/measure/supply.py`, `supply_where.py`
- **Search:** supply of tricks, opening, ทำไมท่าสวยน้อย

27 December 2026

**Question.** Trickster shows few sacrifices that need no blunder ([note 52](52-real-sacrifices.md)). Are they not there, or does he not play them? And could the opening bring more?

## 1. They are not there

**Command.** `python -m makhos.measure.supply --seconds 1740 --seed 31 --out out/s1.json`: Trickster (50,000 nodes) against Master (5,000), 391 openings with both colours, 782 games, 11,528 of his turns with a choice.
At each, a search of 1,000,000 nodes scored the best move, the position before the opponent's move, and every move that gives something away on purpose. Real and sound as in note 52; margins are 95%.

First surprise: 7 in 10 of the real tricks stand in **dead level** positions (the deep search says exactly 0). There nothing matters any more, so almost any offer is "real", and the same one comes back every turn. Without them:

| Turns per game with a real, sound trick | within 0 | 8 | 15 | 30 points of the best move |
|---|---|---|---|---|
| any | 0.077 +/- 0.020 | 0.106 +/- 0.025 | 0.116 +/- 0.026 | **0.132 +/- 0.028** |
| deep (`seen` or `back` 6 or more) | 0.032 +/- 0.013 | 0.049 +/- 0.016 | 0.054 +/- 0.018 | 0.063 +/- 0.019 |
| ทิ้งร่ม | 0.001 | 0.001 | 0.001 | 0.001 +/- 0.003 (one in 782 games) |
| shot | 0.043 | 0.060 | 0.066 | 0.074 +/- 0.022 |
| เซ่น | 0.010 | 0.013 | 0.014 | 0.017 +/- 0.010 |
| slow: down after the captures, back within 8 half-moves | 0.022 | 0.032 | 0.037 | 0.042 +/- 0.015 |

With the dead level positions it is 0.384 +/- 0.064.

**He plays 0.095 +/- 0.024 of the 0.132**, but often only because it is the best move: 0.033 +/- 0.014 a game are chosen *as* a trick. Turns with one there and none played: 0.037 +/- 0.014. The 34 single tricks he missed:

| Why | |
|---|---|
| cost limit in the quick look at all moves | 13 |
| cost limit for เซ่น (3 points) | 7 |
| no finder sees it | 6 |
| another trick was preferred | 5 |
| `is_sen` says no | 2 |
| refuted by `_check` | 1 |

So the supply is the bottleneck. Perfect choice would add about 0.04 a game, a third of it with tricks that cost 8 to 30 points. No single step loses many.

A looser question: turns where the opponent did not blunder and some trick costs at most 30 points, sound or not: 0.265 +/- 0.041. The other half are tricks that give away more than 5% winning chance.

## 2. Where they come up

**Command.** `python -m makhos.measure.supply_where`: self-play games from level openings, both sides, tricks within 8 points at 60,000 nodes. 1302 games to find patterns, 836 from other files and other openings to confirm. Dead level positions left out. Per 100 positions:

| | finding | confirming |
|---|---|---|
| 15 or 16 pieces | 2.39 +/- 0.34 | 2.04 +/- 0.40 |
| 12 to 14 | 2.17 +/- 0.34 | 2.09 +/- 0.40 |
| 9 to 11 | 1.41 +/- 0.31 | 1.11 +/- 0.33 |
| 6 to 8 | 0.33 +/- 0.14 | 0.31 +/- 0.15 |
| no king | 1.93 +/- 0.19 | 1.76 +/- 0.23 |
| one king | 0.76 +/- 0.24 | 0.40 +/- 0.22 |
| score within 30 | 2.89 +/- 0.33 | 2.44 +/- 0.35 |
| score beyond 80 | 0.47 +/- 0.14 | 0.63 +/- 0.20 |
| at most 3 men in the centre | 1.53 +/- 0.29 | 1.52 +/- 0.36 |
| 5 or more men in the centre | 3.01 +/- 0.46 | 2.39 +/- 0.51 |

The rows about the centre are for 9 or more men and no king. Of eight properties of the men it is the only one that held up clearly in both halves.
Real tricks belong to full, level, closed positions. He has about 6.6 such turns a game, so even if all of them had a full centre, that would add roughly 0.03 to 0.06 a game.

## 3. The opening does not help

- **A model of the opening's structure**, fitted on one half, does not predict tricks on the other: correlation 0.016 +/- 0.068. The best quarter by the model: -0.02 +/- 0.09 tricks a game against all.
- **A false lead.** The same opening in both halves gave similar numbers of tricks (correlation 0.50 +/- 0.10). But such games share 37% of their positions on average, trick included. After they part, the correlation is 0.03 +/- 0.09.
- **His own first move.** `python -m makhos.measure.supply_where --first --seconds 1740 --seed 0 --out out/first.json`: 2592 games of two engines with 5,000 nodes. Of the three first moves within 8 points of the best, the one with most tricks in one half brought +0.031 +/- 0.111 a game in the other.
  (6,7)-(5,6) does bring more, +0.10 and +0.09 +/- 0.11 in the two halves, but it is 12 points worse and costs 17 and 18 +/- 6 percentage points of the result.

These counts come from a shallower look and from equal opponents, so they are higher than those in part 1. Only differences within a table can be compared.

## Decision

No change to the way he plays: nothing here promises a rise larger than chance without a loss of score.
What the numbers leave open:

1. Traps for people. A gift needs a mistake, and people make more of them. That can only be learned from their games (`NATURAL` in `cool.py`), not from Master.
2. Paying more: up to 0.13 more tricks a game, for more than 5% winning chance each. That is a matter of taste for the owner, not a finding.
3. The false lead turned around: known lines in which best play runs into a trick could be collected like an opening book. It works only as long as the opponent follows the line. Not tried.
