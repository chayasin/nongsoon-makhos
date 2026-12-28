# 20. Searching for beauty instead of the win

- **Question:** Can Trickster search for beauty instead of the win?
- **Answer:** Yes: 35% more beauty a game (5.71 instead of 4.23) and no fewer wins.
- **Status:** in use
- **Topic:** Trickster and beauty
- **Code:** `makhos/play/cool.py`, `engine/src/cool.rs`
- **Search:** cool search, steering, beauty, สวย, ทิ้งร่ม

**Question.** Trickster is the reason this project exists. It steered towards sacrifices with a slow look two turns ahead that asked only "how likely is a big sacrifice?".
Can it look further, and prefer the *beautiful* one?

## Idea

An ordinary search asks which move wins. This one (`makhos/play/cool.py`) asks how much beauty to expect after a move:

```
beauty of a trick     2 * (most pieces taken in one move - 1) + pieces given + 4 if a king they just made is taken back (ทิ้งร่ม)
                      minimax over offers and forced captures: the opponent takes the way that spoils it most
our turn              the trick that is there now, or 0.85 * the best of our 4 best-looking moves
the opponent's turn   average over 5 answers, each weighted exp(-(best - score) / 25)
```

The last line is the important one. Minimax would assume the opponent sees the trap. A person plays what looks natural, so an answer counts by how good it looks
*at a glance*: one move, then captures only. A glance does not see the trap, so a trap that looks like a good move counts as likely. This is an expectimax search over beauty.

Among moves within Trickster's usual limits, it leaves the best one if another promises at least 0.4 more beauty. The engine still checks that move at full depth before it is played.

## A pretty line is not yet a sound one

The first version compared only the pieces before and after. A deep search (300,000 positions) of the tricks that only the new search found:

| Condition on the position after the trick | Nearly as good as the best move (within 5% winning chance) |
|---|---|
| none | 46% of 26 |
| evaluation at most 50 lower than before | 75% of 16 |
| **at most 25 lower** | **86% of 14** |
| at most 10 lower | 85% of 13 |

Small samples, but the direction is clear. Trickster would not have played the bad ones, but it would have spent moves preparing them.

## Result

210 games per version from the same openings, against players cloned from people, 50,000 positions per move:

| Per game | Before | **3 turns ahead** | 4 turns ahead |
|---|---|---|---|
| Score | 94.3% | 95.0% | 94.3% |
| Tricks | 1.69 | 1.75 | 1.74 |
| Beauty | 4.23 | **5.71** (+1.49 ± 1.09) | 5.82 (+1.59 ± 1.12) |
| Beautiful tricks (5 points or more) | 0.46 | **0.61** (+0.15 ± 0.12) | 0.67 (+0.20 ± 0.14) |
| Time per move | 186 ms | **110 ms** | 188 ms |

About the same number of tricks, but bigger ones. A fourth turn adds nothing measurable and costs 70% more time, so three turns it is.

Giving up more score to set up a trick (`steer=0.10, steer_margin=15`) did *not* bring more beauty in an earlier run: 5.1 points against 7.2 with the normal limits. Forcing tricks does not work; seeing further does.

Against Master at 50,000 positions per move:

| | Score |
|---|---|
| Before (200 games) | 44.5% ± 3.5% |
| Cool search, first version (200 games) | 50.0% ± 3.8% |
| Cool search, final version, both with `net_v6` (240 games) | 48.3% ± 3.1% |

No loss of strength that these matches can show. Against Master the beauty does not grow, because it rarely walks into a trap.

## Limits

- "Natural" is a guess about people (`NATURAL = 25`). Real games of people would show which traps they fall for.
- When several tricks are possible now, the choice still uses the older rules, not this beauty score.

## Commands

```
python -m makhos.measure.tricks 540 4 "cool=0" "cool=3" "cool=4"
python -m makhos.measure.sound_tricks 1 25
python -m makhos.measure.styles --styles trickster --pairs 120 --nodes 50000 --workers 7
```
