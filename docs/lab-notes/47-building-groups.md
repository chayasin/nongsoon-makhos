# 47. Does Trickster get more tricks if he builds groups of pieces?

- **Question:** Does Trickster get more tricks if he builds groups that hold one?
- **Answer:** No: the best of four settings gained 0.020 on the games it was chosen on and 0.002 ± 0.016 on new ones.
- **Status:** off (`groups=0`), finished
- **Topic:** Trickster and beauty
- **Code:** `makhos/play/groups.py`
- **Search:** groups of pieces, building, กลุ่มหมาก

28 December 2026

**Question.** The owner's idea: some groups of pieces always hold a sacrifice. [Note 44](44-groups-of-pieces.md) proved it, and guessed that building such groups could bring up to 0.3 more sound tricks a game. Does it?

    python -m makhos.measure.trickier --workers 3 --seconds 2700 --seed 61 --beginning --human small.pt --mix mix.npz --players human:1100 human:1400 master:5000 master:50000 trickster trickster:groups=8

**How.** `makhos/play/groups.py`. When Trickster finds no trick and no detour towards one, he may play a move at most 8 points worse than the best if it promises a group. The promise: the worth of the best trick that then stands on the board, averaged over the opponent's good answers. Giving one to take two counts 0.3, giving more 0.7, a ร่ม 1. It has to beat the best move's promise by 0.15.

**Answer: no.** The careful setting changes nothing. A looser one looked good on the games it was found with, and the gain was gone on new ones.

## The careful setting

821 openings, both colours, 1,642 games with it and without it, the same luck for both; 95% margins:

| a game | today | change with `groups=8` |
|---|---|---|
| real tricks | 0.147 ± 0.020 | +0.001 ± 0.009 |
| สวยจัด, played | 0.080 ± 0.016 | -0.002 ± 0.007 |
| ร่ม | 0.021 ± 0.007 | 0.000 ± 0.003 |
| score, points in 100 | 77.4 ± 1.9 | -0.5 ± 0.6 |
| moves for a group | | 0.13 |

No kind of opponent showed a change outside its margin.

**Why so little.** He leaves the best move for a group only once in 8 games. Usually he already plays the building move, because his own search for tricks looks three turns ahead, or a good answer breaks the group. The guess of note 44 said that this could be so.

## Looser settings

`groups` is how many points a move may be worse, `group_gain` how much better its promise must be. 1,000 openings each, change against today:

| setting | openings | moves for a group | real tricks (today 0.146) | สวยจัด, played | score, points in 100 |
|---|---|---|---|---|---|
| 8, 0.03 | first set | 0.30 | +0.002 ± 0.012 | -0.004 ± 0.009 | -0.6 ± 0.7 |
| 12, 0.03 | first set | 0.52 | +0.020 ± 0.016 | -0.009 ± 0.010 | -0.5 ± 0.9 |
| 15, 0.03 | first set | 0.65 | +0.021 ± 0.017 | -0.008 ± 0.011 | -1.8 ± 1.1 |
| **12, 0.03** | **new ones** (today 0.166) | 0.49 | **+0.002 ± 0.016** | +0.003 ± 0.011 | -0.7 ± 1.0 |

The setting with 12 passed the rule (more real tricks, at most 1 point lost) on the first set. It was the best of four tried on the same games, so before the new match it was fixed that only new games would decide. They say no.
Both matches with it together give about +0.011 ± 0.011, but that includes the games it was chosen on. A gain up to 0.02 is not excluded; the hoped-for 0.3 is.

**A fault found on the way.** With `--beginning`, `--seed` only changed the order of the openings. Seeds 61, 62 and 63 were the same 1,000 games, and I first took the third for an independent test. Another seed now gives other games.
Matches from the first move in earlier notes are not wrong by this, but two of them with different seeds shared their luck, so they were no independent confirmation of each other.

All numbers: [careful](results/47-groups-match.txt), [8 and 12](results/47-groups-match-2.txt), [12 on new games](results/47-groups-match-3.txt).
