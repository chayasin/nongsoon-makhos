# 16. Losing level positions

**Status:** training round 8 running (2026-12-25)

A 1274-rated player beat Trickster (`net_v4`) in a live game. Two pieces were given in a ทิ้งร่ม, but material stayed level, so that was not the cause by itself.

## Causes
Scores are for us, from searches of 15 to 50 million positions per move with `net_v5`.

1. **No single blunder.** The score slid from about +17 at move 8 to -30, -28, -116 and -181 at moves 9, 12, 13 and 18.
2. **Tempo.** After the ทิ้งร่ม it was 4 against 4, but the opponent was one step from a king and we were three. Four of our six moves lost by force.
   The other two scored -112 and -138, and playing on from there lost both times.
3. **Evaluation too hopeful.** At move 13 the engine played with a score of -50, and `net_v5` says -12 with a normal search. It counts the pieces but not how bad the race is.
4. **Not enough thinking when it mattered.** There were 3:41 minutes left at move 13.

## Changes
- **Think longer when slipping:** in 95 level-looking positions that were already slightly worse, six times the positions searched cut lost games from 67 to 57
  (+0.053 +/- 0.040 points per game).
- **Training on blind spots:** `train/blind_spots.py` collects boards with 8 to 14 pieces and level material that the search scored within 60 of zero and that were
  then lost: 129,861 starts, and 6,834 kept apart. `python -m train.nnue match --starts data/blind_test.npz` measures a network on those.
- Round 8 plays an hour of games from these starts. It is adopted only if it wins from openings twice, as before.
