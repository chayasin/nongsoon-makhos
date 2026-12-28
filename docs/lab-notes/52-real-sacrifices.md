# 52. More real sacrifices? Not yet

- **Question:** Can Trickster show more sacrifices that need no blunder, by looking along best play?
- **Answer:** No: 0.136 a game instead of 0.134 (+0.003 ± 0.052), and more than twice the time.
- **Status:** rejected; the code is not kept here
- **Topic:** Trickster and beauty
- **Code:** `makhos/play/forced.py`, `makhos/measure/real_tricks.py`
- **Search:** real sacrifice, gift, forced, เซ่นจริง

27 December 2026

**Question.** Many of Trickster's tricks are gifts: they are there only because the opponent has just blundered. Can he show more *real* ones, deep and forced, against strong players, without playing worse?

**What a real one is** (`makhos/play/forced.py`). Compare our winning chance before the opponent's last move, if they play their best, with the chance the trick brings.
At most 5% more: real. Otherwise a gift. The first test run showed a hole in this: when *our* trick throws an advantage away, the chance does not rise either, and the trick looked real.
So a trick must also be `sound`: it brings at most 5% less than we had, and at least 25% in all. The finder now marks เซ่น as well (the test of `sen.py`), and measures
`seen` (search depth from which the sacrifice stays the choice) and `back` (half-moves until the material is back).

**Tried,** for opponents rated 1200 or more, or unknown (`against()` in `styles.py`):

1. Steering: follow the best play of both sides for 12 half-moves after each move close to the best, and prefer the one on whose road a real trick or เซ่น lies. Simple two-for-ones do not count.
2. A trick that was handed over must be within 5 points of the best move.
3. A trick that is not the best move must hold in a search three half-moves deeper.
4. Of several good tricks: a ทิ้งร่ม or long chain first, then the one a search sees latest.

The limits on what he may give up are the old ones.

**Command.** `python -m makhos.measure.real_tricks --seconds 1780 --seed 2027 "" "forced=12,honest=True"`: 50,000 nodes against Master with 5,000, the same 176 openings with both colours, 352 games a setting, not the openings used while building it.

| Per game, 95% margins | before | now | change |
|---|---|---|---|
| Score | 63.5% +/- 3.1 | 62.6% +/- 3.0 | -0.9 +/- 2.8 |
| Real and sound tricks | 0.134 +/- 0.047 | 0.136 +/- 0.044 | +0.003 +/- 0.052 |
| of these ทิ้งร่ม / shots / เซ่น | 0.014 / 0.082 / 0.037 | 0.017 / 0.080 / 0.040 | all within the margin |
| Real, sound and deep (`seen` or `back` 6 or more) | 0.057 +/- 0.028 | 0.048 +/- 0.022 | -0.009 +/- 0.029 |
| Gifts | 0.051 +/- 0.026 | 0.057 +/- 0.027 | +0.006 +/- 0.026 |
| Tricks that cost us more than 5% | 0.060 +/- 0.032 | 0.068 +/- 0.029 | +0.009 +/- 0.033 |
| Steering moves | 1.13 +/- 0.15 | 1.31 +/- 0.17 | +0.18 +/- 0.15 |
| Time per move | 124 ms | 278 ms | +153 +/- 23 |

**Result.** It does not work. Nothing but the time and the number of steering moves changed by more than chance. A gain of more than about 0.05 real tricks a game (4 in 10 more) is unlikely, a smaller one cannot be excluded.
A smaller run before, 44 openings, with 8 and with 12 half-moves, showed no difference either.

**Why, probably.** He steers only 0.18 times a game more, because within 8 points of the best move there is seldom one that leads to a forced trick. [Note 53](53-why-real-tricks-are-rare.md) looks into it.

**Correction.** More than half of the "real" tricks above stand in dead level positions (score exactly 0), where almost anything is real. Without them it is 0.060 +/- 0.029 before and 0.048 +/- 0.023 now
(-0.011 +/- 0.033): about as many as gifts, and still no gain. Note 53 leaves them out. Against people, who blunder more, gifts will be more frequent; that was not measured.

**Decision.** Not in use: every version plays as before. The finder, `sound` and the measuring tool stay.
The mode itself (`against()`, `prospect()`) is not kept here.
