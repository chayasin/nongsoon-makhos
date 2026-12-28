# 03. Play styles

- **Question:** How can one engine have several characters?
- **Answer:** Styles choose among moves that a search says are close to the best. The first ones were too alike.
- **Status:** in use, livelier since [10](10-fun-styles.md)
- **Topic:** Trickster and beauty
- **Code:** `makhos/play/styles.py`, `sacrifice.py`
- **Search:** styles, Master, Explorer, Annoying, Trickster, Risky, สไตล์, เซ่น

**Why:** the point is fun. Styles pick among moves that search says are close to the best.

| Style | Choice | Allowed drop in win chance (starting values) |
|---|---|---|
| Master | strongest move, exact table in endgames | 0 |
| Explorer | sound moves the policy rates as unusual | 5% |
| Annoying | any playable sacrifice, as often as possible | 10% |
| Trickster | normal play until a sacrifice of 2+ pieces or a king works, then plays it | 2% |

## Do
1. `play/styles.py`: choose a move from root statistics (visits, mean values, priors). Take the search as a function so task 1 can replace `train/mcts.py` later. Low-visit values are unreliable; guard against them.
2. `play/sacrifice.py`: detect sacrifices by following the forced captures after a move. Separate a real sacrifice from an even exchange. Report pieces and kings given, and what is won back.
3. Use the tablebase for exact moves with 4 or fewer pieces. A won endgame must actually be won, so prefer the fastest win.
4. Add an optional `style` to `/ai-move`, keeping existing requests working, and a style picker in the web app. Keep difficulty (simulations) separate from style.

## Done when
- Hand-made positions show each style making its intended choice, and refusing unsound sacrifices.
- Short matches report each style's score against Master and how often it sacrifices.
- The API is tested by real requests, including one without `style`.

## Result
**Built:** `play/board.py` (conversions), `play/sacrifice.py`, `play/styles.py`, `play/match.py` (measurements), `/styles` and
`style` + `nodes` in the API, style and difficulty pickers in the web app, `tests/test_styles.py`.

**Run it:** `python -m uvicorn api.main:app --port 8000`, then in `webapp/` `python -m http.server 1010` and open
`http://localhost:1010`. The API needs `data/tablebase_4.npy` for styles (503 without it).

**API:** `POST /ai-move {"style": "annoying", "nodes": 50000}`. The answer gains `ai`: reason, score, win chance, sacrifice.
Requests without `style` use the old network search, unchanged. An unknown style gives 422.

## Decisions
- **Engine:** `engine/alphabeta.py`, not the network (coordinator's change, see task 6). The normal move comes from
  `search()`, not from the best score of `analyse()`: at equal nodes `search()` scored 62.1% +/- 5.5% against it
  (70 pairs, 20,000 nodes, old evaluation), because it looks about one ply deeper.
- **Second look:** a style's wish must first pass `analyse()`, then a search of its own to the depth the best move got.
  So a style costs more than Master when it wants something: 8 times the nodes in the worst case, usually much less.
- **Limits are win chances** as in the table above, converted with `SCORE_SCALE`: 1 / (1 + exp(-score / 45)).
  In an even game 2% / 5% / 10% are about 4 / 9 / 18 hundredths of a man; far ahead a whole man costs almost nothing.
  Explorer is also capped at 10 hundredths. All limits are fields of `Style`; the win-chance and score limits are also options of `play.match`.
- **Trickster got 10% instead of 2%:** no measurable loss of strength, and more big sacrifices in open games (table in Log).
  Annoying at 20% did not sacrifice noticeably more, so it stays at 10%.
- **Safety:** a proven win may only be swapped for another proven win within 50 plies. A proven loss is never chosen if
  something else exists. With 4 or fewer pieces every style plays the exact best move.
- **What is a sacrifice:** captures are followed until nobody can capture, each side choosing what is best for it in
  material (king = 3 men). *Exchange*: equal worth comes back. *Loss*: every other move loses as much. *Sacrifice*:
  material stays missing by choice. *Combination*: given first, more comes back, with up to 2 further forcing offers.
  "Big" = 2+ pieces down or a king given. A man that promotes and is taken at once counts as a man.
- **Capture paths:** several paths can share one action, so styles choose among paths and play the path itself.
- The network's only job is telling Explorer what is usual (policy at most 35% of the favourite move).

## Findings for others
- `MakhosEnv.step` plays the first path in the engine's order when paths share an action. For player 2 that is the
  **last** one in `tablebase.generate` order, because the board is turned round. Code that maps an action to the first
  generated path (tasks 1, 4, 6) can therefore play or score a different move than the environment.

## Log
All matches: `python -m play.match --pairs N --nodes M`, style against Master with equal nodes, random openings and
book middle games, colours swapped. "Open" = before either side has a proven result.

**Superseded, network with MCTS (`iter_170`, 200 simulations, 30 pairs):** Explorer 82.5% +/- 6.7%, Annoying 45.0% +/- 8.3%,
Trickster 49.2% +/- 5.5%. Not a fair test: styles used up to 7 extra searches per move. That code is removed.

**Superseded, alpha-beta with the hand-written evaluation (10,000 nodes, 100 pairs):** Explorer 36.8% +/- 4.3%,
Annoying 45.8% +/- 4.4%, Trickster 50.0%. Fitted `SCORE_SCALE` was 50.

**Current, alpha-beta with `eval_v1.npy`:**
- `--calibrate --pairs 100 --nodes 20000`: scale 45. Score +50..150 gave 88% results, +150..300 gave 99%.
- Final settings, `--pairs 40 --nodes 50000 --seed 4` (the web app's "Hard"), 80 games per style:

| Style | Score against Master | Sacrifices per game, style / Master | Same, open games only | Big ones, open games only |
|---|---|---|---|---|
| Explorer | 48.8% +/- 5.5% | 1.46 / 1.30 | 0.82 / 0.71 | 0.16 / 0.12 |
| Annoying | 49.4% +/- 2.1% | 1.66 / 1.23 | 1.14 / 0.68 | 0.20 / 0.12 |
| Trickster | 50.0% +/- 0.0% | 1.32 / 1.24 | 0.82 / 0.71 | 0.23 / 0.15 |

  Explorer played 9.2 unusual moves in 17.6 free turns per game. +/- 0.0% means every pair of games was split.
- `--pairs 100 --nodes 10000 --seed 1`: Explorer 46.8% +/- 5.0%, Annoying 49.5% +/- 1.8% (final settings).
- Limits, `--pairs 60 --nodes 10000 --seed 2`, sacrifices / big ones per open game:
  Annoying 10% 1.32 / 0.25, 20% (floor 30%) 1.42 / 0.26. Trickster 2% 0.87 / 0.17, 10% 0.93 / 0.23, 20% (floor 30%) 0.97 / 0.25.
- `pytest tests/test_styles.py`: 21 pass, including won 4-piece endgames won in the exact number of plies by every style.
- Real requests against uvicorn: old request without `style`, all styles at 300 / 50,000 / 500,000 nodes, unknown style (422).
  At 500,000 nodes a move took up to 1.6 s on the busy PC. The web page was driven in headless Chrome with real clicks.

## Doubtful or left
- Master already sacrifices about once a game, so Annoying and Trickster differ from it less than their names suggest.
  Big chances in open games are rare: Trickster takes one in about 1 game in 4 or 5. The matches are against Master, which
  avoids allowing them; nothing has been measured against people.
- Master, Annoying and Trickster are deterministic, so the same moves against them give the same game.
  Explorer varies.
- Detection counts forced captures only. A sacrifice that needs a quiet move in between counts by its first part.
- The difficulty levels (300 / 3,000 / 50,000 / 500,000 nodes) are guesses, not tested on people.
- After an evaluation change: rerun `--calibrate`, set `SCORE_SCALE`, and repeat the matches. Tests use the fixed hand weights.
- The search treats the first repetition of an earlier position as a draw and does not know the 50-ply rule.

### Retuned for `net_v2` (main)
- `SCORE_SCALE` recalibrated from 45 to 40 (9,476 positions).
- Annoying and Trickster: `max_drop` 0.10 -> 0.25, `min_chance` 0.40 -> 0.25. 60 games each against Master, 10,000 nodes,
  counts per game before the result is decided, style / Master (`results/styles_net_v2_*.txt`):

| Style, limits | Score vs Master | Sacrifices | Big sacrifices |
|---|---|---|---|
| Annoying, old | 50.0% +/- 0.0% | 0.93 / 0.55 | 0.12 / 0.07 |
| Annoying, new | 38.3% +/- 7.3% | 1.17 / 0.52 | 0.17 / 0.03 |
| Trickster, old | 50.0% +/- 0.0% | 0.68 / 0.58 | 0.15 / 0.07 |
| Trickster, new | 50.0% +/- 0.0% | 0.72 / 0.58 | 0.22 / 0.05 |

- Openings now vary (`variety`, up to 5 points while 14 or more pieces are left).
- Still open: Trickster does not steer towards sacrifices.
