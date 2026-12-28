# 16. Losing level positions

- **Question:** Why was a level position lost, and does training on such positions help?
- **Answer:** Lost by tempo, without one big mistake. Thinking longer lost 57 instead of 67 of 95 games; round 8 brought nothing (49.8% twice).
- **Status:** in use (thinks longer when it slips); training round 8 rejected
- **Topic:** Engine
- **Code:** `makhos/learn/blind_spots.py`
- **Search:** blind spots, round 8, tempo, think longer, จุดบอด

**Then:** done (2026-12-25). Thinking longer was adopted; training round 8 brought no gain, so `net_v5` stays.

Trickster (`net_v4`) lost a live game. Two pieces were given in a ทิ้งร่ม, but material stayed level, so that was not the cause by itself.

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
- **Training on blind spots:** `makhos/learn/blind_spots.py` collects boards with 8 to 14 pieces and level material that the search scored within 60 of zero and that were
  then lost: 129,861 starts, and 6,834 kept apart. `python -m makhos.learn.nnue match --starts data/blind_test.npz` measures a network on those.
- Round 8 played an hour of games from these starts: 77,078 games, 1,583,450 positions.

## Result of round 8
Raw output: `results/nnue_round8.txt`. All matches against `net_v5`, 1,608 games each.

| Network | Openings | Openings, second match | Blind spots kept apart |
|---|---|---|---|
| First fit, equal nodes | 32.2% +/- 1.7% | - | - |
| Refit, equal nodes | 49.8% +/- 1.7% | 52.5% +/- 1.7% | 49.9% +/- 0.9% |
| Refit, equal time | 49.8% +/- 1.7% | 49.8% +/- 1.7% | 50.1% +/- 0.9% |

The first fit could only raise scores ([note 17](17-output-signs.md)). Errors against the search on the same held-out positions:

| Network | All | Old positions | Blind-spot games |
|---|---|---|---|
| `net_v5` | 0.1274 | 0.1227 | 0.1645 |
| Refit, start 1 | 0.1261 | 0.1217 | 0.1609 |
| Refit, start 2 | 0.1266 | 0.1221 | 0.1620 |
| Refit without the new positions | 0.1275 | 0.1228 | 0.1645 |

So the new games teach a little about their own kind of position, too little to win games. Next idea: label the blind spots with a much deeper search and weight them more.
