# 10. More fun, same strength

- **Question:** How do the styles become livelier without getting weaker?
- **Answer:** Steering towards sacrifices, unusual moves, and เซ่น that cost next to nothing. Every allowed เซ่น cost 4.1 ± 1.4 points, so there is a limit.
- **Status:** in use
- **Topic:** Trickster and beauty
- **Code:** `makhos/play/styles.py`, `sen.py`
- **Search:** steering, Explorer, Risky, pressure, rare, เซ่น, ความสนุก

**Goal (user):** competitive with good club players, fun to play, not a perfect bot, which is boring.
Annoying always finds a way to sacrifice; the trick player plays normally but goes for beautiful sacrifices (several pieces or a king).

## Do
1. Flair by situation: allow riskier, prettier moves when clearly ahead; play soundly when level or behind. Never throw away a proven win.
2. Trickster steers: among moves close to the best, prefer those after which a sound big sacrifice is likely to be available to us soon.
   Say how "likely" is judged, and what it costs in time.
3. Keep the public interface of `play/styles.py` so the copy can replace it. Keep limits configurable.

## Measure
Score against Master, big sacrifices per open game, and time per move at 500,000 nodes.
Compare with today's Trickster under the same conditions. Report "no improvement" if that is the result.

## Log
Wording: the user corrected the meaning of ทิ้งร่ม. Runs before the "Corrected ทิ้งร่ม" entry counted **shots**, and called the reason `umbrella`;
this log now says "shot" for them. Result files keep the old word "umbrellas".

**Built (in `play/styles_next.py`; `play/styles.py` and `play/sacrifice.py` are untouched)**
- *Flair by situation:* the win chance a style may give up grows from `level_drop` (level or behind, up to 55%) to `max_drop` (from 80%).
  Trickster 6% -> 40%, floor 42%; Annoying 12% -> 30%, floor 38%. Today's version allows 25% everywhere.
  A proven win is only swapped for a proven win within 30 plies (today 50), well short of the 50-ply draw.
- *ทิ้งร่ม* (`find_rom()`: the opponent is made to capture into a king, which we take back): reason `umbrella`, always tried first.
  *Shots* (`find()`: a piece given, two or more taken back at once): reason `shot`, ranked by `size` beside the big sacrifices
  (two men down 2, plain shot 2.5, king 3 or more). Same limits and full-depth check for both. `find_rom()` takes 0.6 ms a position on average
  (95% 2.6 ms, most 40 ms in 5,000) against 1.4 ms for the sacrifice analysis next to it, so steering counts coming ทิ้งร่ม too.
- *Steering*, reason `steering`: if nothing works now, up to 6 moves close to the best are compared (10% win chance; at most 15 points unless
  clearly ahead), and the best is left only for a gain of 0.05 and after the full-depth check. Two ways to judge "likely" (`STEER_BY`):
  - `search`: 1,000-node searches score the opponent's answers; an answer 25 points worse is e times less likely. The likelihoods of answers
    after which a big sacrifice or shot passes the style's own limits are added up, two of our turns ahead (the second counts 0.8).
    Off below 50,000 nodes.
  - `net`: `umbrella.soon()`, almost free, at every difficulty. `both` adds the two.
- `scripts/match_styles.py` (new, outside my list of files): versions play alternately from the same positions, each against today's Master.

**Tuning runs** (`engine/alphabeta.py`, Trickster without shot; big sacrifices per game before the result is proven)
- `results/styles_next_tune1.txt`, equal 10,000 nodes, mixed starts, 60 games: old 0.30, first version 0.30 (without steering 0.23). No improvement.
- Reason, from 60 games: while the win chance is 30-80%, a big sacrifice costing at most 12% exists about 0.02 times a game. They exist when
  clearly ahead, or already lost. So looser limits alone cannot give more; the position has to be made.
- One-turn search prospect predicts well (120 games): a big sacrifice followed on 0.5% of turns after prospect 0, 17% after 0.1-0.6, 67% after 0.6-1.
- `results/styles_next_tune2.txt`, `styles_next_tune3.txt`, 10,000 nodes against Master at 1,000, real starts, 120 games each, same seed:
  old 0.36; one-turn steering 0.38 to 0.42; two turns 0.49; two turns with the looser limits now used 0.55 (each +/- 0.10 to 0.14). Scores 77.5% to 81.7%.
  These settings were picked on this seed, so only the runs below count as evidence.
- I ran 3 workers for about 5 minutes (18:57-19:02) while round 4 was still running, before reading the new limit; stopped and discarded.

**Final runs** (`engine/alphabeta_next.py` as of 19:03, fresh seeds)
- `match_styles.py --real --versions old none search net_eager both --nodes 50000 --master-nodes 5000`, 120 games per version (net_eager 72), seeds 401-405 and
  421-426 (`results/styles_next_weak_50k.txt`). Counts are the style's own, per game before the result is proven:

| Version | Score vs weaker Master | Big sacrifices | shot | Either | Games with either | CPU per free move, mean / 95% |
|---|---|---|---|---|---|---|
| today's Trickster | 80.4% +/- 5.6% | 0.17 +/- 0.07 | 0.20 +/- 0.07 | 0.36 +/- 0.11 | 29% | 0.18 / 0.36 s |
| new, no steering | 77.5% +/- 5.9% | 0.21 +/- 0.09 | 0.28 +/- 0.09 | 0.48 +/- 0.13 | 37% | 0.17 / 0.30 s |
| **new, steering by search** | 74.6% +/- 6.2% | 0.34 +/- 0.10 | 0.35 +/- 0.10 | 0.64 +/- 0.16 | 43% | 0.40 / 1.07 s |
| new, search + `soon()` | 75.8% +/- 5.9% | 0.33 +/- 0.09 | 0.35 +/- 0.09 | 0.64 +/- 0.15 | 45% | 0.40 / 1.08 s |
| new, `soon()` alone, gain 0.01 | 68.1% +/- 8.9% | 0.19 +/- 0.09 | 0.26 +/- 0.11 | 0.42 +/- 0.14 | 35% | 0.19 / 0.31 s |

  Paired by starting position, new (search) minus today's: score -5.8 +/- 7.8 points, big or shot +0.28 +/- 0.20 per game.
  Search steering against no steering: score -2.9 +/- 7.1, rate +0.16 +/- 0.20, so steering on its own is not proven here.
- **Decision:** steer by search. `soon()` added nothing to it (rate 0.00 +/- 0.13) and did not help alone, so it is not used and its code is removed
  from `styles_next.py`. With the 0.05 gain, `soon()` alone hardly ever steered (0.15 moves per game).
- Same runs after seeds 406 and 427, 132 games per version (net_eager 84): today's 81.4%, no steering 76.9%, search 73.5%, both 75.0%, net_eager 68.5%.
  Paired, search minus today's: **score -8.0 +/- 7.5 points**, big or shot +0.30 +/- 0.19. So the gain is not free on these positions.
- Smaller limits on the same positions (124 games, `results/styles_next_careful.txt`; steering 5% / 8 points, `max_drop` 25% or 15%): score still
  -7.3 +/- 6.1 and -6.9 +/- 6.1 against today's, while the rate gain shrank to +0.12 +/- 0.14 and +0.10 +/- 0.14. Being more careful lost the fun
  and did not win back the points, so the limits stay. All these comparisons share the same 81.4% sample of today's version, which may have been lucky;
  fresh positions decide (next entry).
- The 500,000-node run started with the old plan was stopped before its first result.
- Fresh run, 160 games per version (`results/styles_next_confirm.txt`): today's 82.5%, no steering 77.2%, new 76.2%; big or shot 0.40 / 0.46 / 0.89.
- **Flaw found in all of the runs above:** my script reused the same random seeds in every batch and one random move each gave only 42 different starts in 80,
  so games were partly repeated and the intervals above are too narrow. A sign of it: version "no steering" lost most of its points in games that split at
  a random opening choice, which it makes the same way as today's. Fixed (new seeds per batch, two random moves each) and repeated:
- **Main result**, `--versions old none new --nodes 50000 --master-nodes 5000`, seeds 801-812, 192 different games each (`results/styles_next_confirm2.txt`):

| Version | Score vs weaker Master | Big sacrifices | shot | Either | Games with either | CPU per free move, mean / 95% / most |
|---|---|---|---|---|---|---|
| today's Trickster | 77.6% +/- 4.3% | 0.21 +/- 0.07 | 0.22 +/- 0.07 | 0.42 +/- 0.10 | 32% | 0.14 / 0.27 / 0.42 s |
| new, no steering | 76.0% +/- 4.8% | 0.20 +/- 0.07 | 0.19 +/- 0.06 | 0.39 +/- 0.09 | 31% | 0.12 / 0.22 / 0.34 s |
| **new** | 74.2% +/- 4.2% | 0.41 +/- 0.08 | 0.39 +/- 0.08 | 0.77 +/- 0.12 | 54% | 0.27 / 0.78 / 1.63 s |

  Paired, new minus today's: big or shot **+0.35 +/- 0.15**, score **-3.4 +/- 5.4 points**. Big sacrifices while the win chance is 10-90%: 0.21 against 0.10.
  All of the gain comes from steering (+0.39 +/- 0.14 against no steering). Liking shot without steering adds nothing: today's version already plays them,
  because they are usually the best move.
- 500,000 nodes, equal Master, 12 games each, seed 700 (`results/styles_next_500k.txt`): time per free move, CPU mean / 95% / most: today's 1.21 / 2.42 / 3.08 s,
  new 1.35 / 2.61 / 3.36 s, so about 0.14 s more. Score 54% +/- 20% and 62% +/- 21%; big or shot 0.75 +/- 0.43 and 0.58 +/- 0.29. Too few games to
  compare either; the higher rate is therefore **not shown** at 500,000 nodes or against an equal opponent.
- Annoying, 10,000 nodes against Master at 1,000, 100 games each, seed 900 (`results/styles_next_annoying.txt`): score 83.0% +/- 4.9% (today's 75.0% +/- 7.7%),
  sacrifices 1.78 (1.87), big ones 0.29 +/- 0.11 (0.20 +/- 0.10). Probably stronger, about as many sacrifices.
- `pytest tests/test_styles_next.py tests/test_styles.py`: 46 pass.

**Corrected ทิ้งร่ม** (final version; `match_styles.py --real --workers 5 --versions old new`, per game before the result is proven)

| Nodes, Master's nodes, games each | Version | Score | ทิ้งร่ม | Shots | Big sacrifices | Any | Games with any | CPU per free move, mean / 95% |
|---|---|---|---|---|---|---|---|---|
| 50,000, 5,000, 180 | today | 78.1% +/- 4.6% | 0.08 +/- 0.04 | 0.21 +/- 0.06 | 0.18 +/- 0.07 | 0.43 +/- 0.11 | 30% | 0.16 / 0.31 s |
| (`results/styles_next_rom_50k.txt`, seed 1001) | new | 77.8% +/- 4.3% | 0.04 +/- 0.03 | 0.32 +/- 0.08 | 0.43 +/- 0.09 | 0.77 +/- 0.14 | 51% | 0.35 / 1.06 s |
| 500,000, 50,000, 80 | today | 76.2% +/- 5.8% | 0.05 +/- 0.05 | 0.17 +/- 0.09 | 0.19 +/- 0.09 | 0.40 +/- 0.14 | 32% | 1.57 / 3.22 s |
| (`results/styles_next_rom_500k.txt`, seed 1002) | new | 71.2% +/- 6.0% | 0.14 +/- 0.08 | 0.26 +/- 0.10 | 0.25 +/- 0.11 | 0.60 +/- 0.18 | 41% | 1.75 / 3.52 s |

- Paired, new minus today's: 50,000 nodes score -0.3 +/- 5.9 points, any +0.33 +/- 0.16; 500,000 nodes score -5.0 +/- 7.1, any +0.20 +/- 0.21.
- Score over the 452 games each of `confirm2` and these two runs: -2.4 +/- 3.5 points.
- ทิ้งร่ม over both runs (260 games each): difference 0.00 +/- 0.04 per game. **No increase shown.** A chance is on the board only 0.1 to 0.2 times a game.
- A forced win may be slowed to one in at most 30 plies (`MAX_WIN_PLIES`, was 50).

**Recommendation:** replace `play/styles.py` with `play/styles_next.py`. It is clearly more lively at 50,000 nodes and probably at 500,000,
for a loss of strength that is not measurable here but may be a few points. It does not deliver more ทิ้งร่ม.

**Doubtful or left**
- Opponents were Master with ten times fewer nodes, not people. How people answer is a guess (`REPLY_SCALE`).
- `SCORE_SCALE` (40) was fitted to `net_v2`; recalibrate for `net_v3`.
- Steering is off below 50,000 nodes, so the easier web levels do not get it.
- Not checked in the web app. The new reasons `steering`, `umbrella` and `shot` may need a label there.
- After replacing: `tests/test_styles_next.py` and `scripts/match_styles.py` import both modules, so keep a copy of the old one or adapt them.

**After the agent's report (main session)**
- `play/styles.py` is now the new version; the old one is `play/styles_v1.py`, for comparisons only.
- Fun inside the exact endgames. Won: Trickster and Annoying take a sacrifice that still wins, within 48 plies (user: "I prefer cool trick for the
  trickster even if it takes much more moves"; the capture restarts the draw count), or make a detour towards one. Drawn: every style sets the trap
  with the most losing answers (51% against 38% for a random drawing move, on 31 positions).
- Played out against the longest defence from 89 won 4-piece endgames: 89 won, 76 with a trick, 22 plies on average against 15 for the quickest win.
- **Risky** (user: "more of the trickster, but take more risk to play cool trick, can lose, but fun to play with", "mixed with explorer also"): Trickster's
  tricks with much looser limits (28% win chance when level, 55% when ahead, never below 20%), more steering, and in between unusual moves like a bold
  Explorer (at most 8% and 18 points). Proven wins are still never given away. Measured in `results/risky_vs_master.txt`.
- **Stronger Explorer** (user: "strengthen the explorer agent"), being tested: `pressure` makes it prefer the unusual moves that are hard to answer, where the
  natural reply is a mistake. Off by default until it wins. `scripts/match_human.py` tests it against networks trained on games of people, with a small
  search. First try, 3,000 nodes against 100 and 1,000: +1.2% +/- 1.3% and 0.0% +/- 2.1%, but Explorer scored 92 to 98% there, too much to tell anything.
- **เซ่น** (user): a sacrifice that takes nothing back, to open a way, win space or block a path. `play/sen.py`: after the forced captures and 8 more
  half-moves, the material must still not be taken back (a new king does not count as taking back), the giver must not be clearly worse, and another
  move must have kept the material. Found in 11 moments of 55 recorded games. Trickster and Risky look for it after ทิ้งร่ม, shots and big sacrifices.
  Measured (3,000 nodes, 238 pairs against cloned players): with every allowed เซ่น Trickster scored 78.7%, without 82.8%, so -4.1% +/- 1.4%.
  Trickster now gives up at most 3 points for one (`sen=3`, being measured), Risky up to 60.
- **Explorer `pressure=1` switched on.** Against cloned players: +1.5% +/- 1.2% (344 pairs), then +0.6% +/- 1.0% on new positions (621 pairs), so a small
  gain at best. Against Master 52.5% +/- 5.8% (47.5% +/- 5.2% before) with 9.1 unusual moves a game (8.2 before): no sign that it costs anything.
  With the 3-point limit it costs nothing: 83.5% with and 83.6% without (501 pairs, difference 0.0% +/- 0.2%), about one in ten games has one.
