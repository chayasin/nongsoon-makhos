# 15. Tempting to beat

- **Question:** Can an opponent give everybody a real chance?
- **Answer:** Yes: Rival gives back what it is ahead and ends in about even games.
- **Status:** in use in the local web page, never for rated games
- **Topic:** Rival and levels
- **Code:** `makhos/play/styles.py` (rival), `skill.py`, `makhos/measure/fun.py`
- **Search:** Rival, tempting to beat, close games, สูสี

**Goal (user):** "the main thing I want is not perfect AI, but the one that fun to play with, tempting to beat."
What counts for the fun styles: close games, a real chance for the player, comebacks, tricks.
Master is the exception: it should become as strong as possible, so the engine work (task 13) continues.

**Rival** plays at full strength while level or behind. When clearly ahead it spends the lead on sacrifices and daring moves until the game is close again.
It never throws a proven win away and plays exact endgames for real, so a win against it is earned. `target` moves the balance: below 0 the player gets an edge.

**Where:** the web app. Not for rated games anywhere: easing off on purpose would distort other people's ratings.

## Measure
Against players of different strength (the engine with few nodes): share of games won by the player, and how long the game stays open.

## Log
- First measurement, **not usable** (`results/match_fun_unfair.txt`): "the player beats Master in 6 to 7% of games". A replay showed that Master lost only two
  starting positions, both random openings it was already losing (-102 and -251). From about level positions it lost none of 36 games (7 draws, all against
  3,000 nodes). The slower styles had also played fewer and different positions, so the styles could not be compared either. `scripts/match_fun.py` now uses
  the same level positions for every style, each with both colours.
- **Rival adapts** (user: "rival more adaptive"): `play/skill.py` takes the player's last 6 real choices and the win chance each lost, and moves Rival's
  target from +25 (no mistakes) to -70 (0.2 lost per move). Used by the web app and `scripts/match_fun.py`.
- Queued: see the roles below (`results/weird_and_tricky.txt`).
- **Roles** (user: "trickster still need to be good, we put the weird and unconventional move to the explorer and the more trick on the gambler (the risky)"):
  Trickster stays strong, Explorer gets the weird moves, Risky gets the most tricks. The queued Trickster variants with more steering were dropped.
  Tested instead: weirder Explorers, Riskys with more steering and wider limits, and a Trickster that pays less for steering
  (it once gave up 29 points for that in a live game).
- Results, 80 games each against an equal Master (`results/weird_and_tricky.txt`):
  - Trickster paying less for steering (5%, 8 points): 49.4% +/- 4.5%, big sacrifice in 28% of games. Before: 45.6% +/- 5.8%, also 28%. **Adopted.**
  - Risky with more steering: 31.2% and 27.5%, big sacrifice in 29% and 25% of games. Before: 36.2% and 32%. More losses, not more tricks: dropped.
  - Explorer with only rarer moves: 45.6% twice, but fewer unusual moves (6.4 and 4.8 a game instead of 8.2). Next: the old 35% with the wider limits.
- Fair `match_fun` (60 games each, player with 3,000 nodes): the player beats Master in 3%, Trickster 7%, Explorer 10%, Risky 12%, Rival 17% of games.
- Explorer with wider limits (10%, 22 points) and `pressure=1`: 46.9% +/- 6.6%, 9.7 unusual moves a game. **Adopted**, as the user wants it weird.
  Being tested: `rare`, which prefers the least expected of the sound moves (`results/explorer_rare.txt`).
- `rare=0.10`: 46.7% +/- 4.7% (120 games). How expected the chosen moves are on 563 positions, by the network's own probability (median; share below 1%):
  start of the evening 6.9%, 11%; wider limits 6.3%, 12%; `rare=0.10` 5.8%, 14% (**adopted**); `rare=0.25` 4.8%, 15% (match running).
- `rare=0.25`: 48.8% +/- 5.1% (120 games), 9.0 unusual moves a game. **Adopted.**
- Rival's target (60 games each, player with 3,000 nodes): 0 gives the player 20% wins and 53% draws, -30 gives 32% and 43%, -60 gives 70% and 23%.
  **-30 adopted**: about even (53%), and still open in 56% of moves.
