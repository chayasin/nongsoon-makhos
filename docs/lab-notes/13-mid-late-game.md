# 13. The mid-late game

- **Question:** How do we get stronger with 5 to 11 pieces?
- **Answer:** An exact table for 5 pieces and games from chosen starts: `net_v4` and `net_v5`, both won twice.
- **Status:** in use
- **Topic:** Network and training
- **Code:** `makhos/engine/tablebase.py`, `makhos/learn/backward.py`, `midlate.py`
- **Search:** 5-piece table, rounds 6 and 7, chosen starts, ปลายกระดาน

**Request (user):** train the late game much more: not the very end (already exact up to 4 pieces), but the mid-late game, about 5 to 11 pieces.

## Steps
1. Measure where the normal search loses most, on positions from live games (`results/stage_errors.txt`).
2. Exact table for 5 pieces, so that searches from 6 to 9 pieces end in exact results. Check it against the 4-piece table and random deep searches.
3. New lessons: games started from mid-late positions, searched with that table; then a network fitted with more weight on this stage.
4. Adopt each part only if it wins a match at equal time, from mid-late starting positions and from openings.

## Log
- Same positions, network trained on 5-11 pieces only against one trained on everything: search error 0.1441 against 0.1453, outcome loss 0.3880
  against 0.3881 on 129,168 held-out positions. Specialising alone gives nothing; better lessons are needed.
- Normal search (20,000 nodes) judged by one of 500,000, 645 positions from live games: win chance lost per move 0.72% +/- 0.34% with 5-7 pieces,
  1.94% +/- 1.00% with 8-10, 1.66% +/- 0.92% with 11-13, 2.00% +/- 1.03% with 14-16. Moves that lose over 10%: 1.7%, 7.5%, 6.7%, 5.7%.
  So 5-7 pieces are handled best; 8-13 have the most serious slips, though the difference from 14-16 is within the margins.
  Lessons should centre on 8-13 pieces, and the 5-piece table should help because those games run into it. The judge shares the evaluation, so shared misjudgements do not show.
- Learning is not blocked: no dead units, a small set can be memorised (error 0.178 to 0.025), and the error on trained-like and held-out games is close
  (0.132, 0.135). The network is too small for all it should know, and a wider one is too slow; update it incrementally instead.
- User's idea: work backward from good sacrifices to boards that can lead there. `train/backward.py` takes moves back from sound sacrifices and
  checks each step with the rules. The boards start self-play games, so the labels stay honest when the opponent has a better reply.
- 5-piece table: 139,450,808 positions (won 54.5%, drawn 8.8%, lost 36.7%), longest win 99 plies, 563 s to build. 1,415,732 random positions agree with
  their moves without exception, and the 4-piece part is identical. Against the 4-piece table at 50 ms per move: from openings 53.7% +/- 2.5% (476 games),
  from 8-11 pieces 50.9% +/- 0.4% (1,880 games, many already decided at the start). **Adopted** in `engine/tablebase.py`.
- Backward from sacrifices, 12 minutes: 576 ทิ้งร่ม, 2,634 shots and 467 big sacrifices gave 49,696 boards 2 to 6 half-moves earlier.
- Round 6 (running): 60 minutes of games at 10,000 nodes from those boards plus random self-play positions with 8 to 13 pieces.
- A drawn live game checked move by move (user: "have many moves to win"): from 8 pieces down no winning move was found for us. At the four choices with
  6 to 8 pieces every legal move was searched on its own with 2M nodes; most others lose by force. The clearest slip was earlier: a steering
  move at 16 pieces scored -13 at 5M+ nodes, against +16 for the best move.
- **Round 6 adopted as `engine/net_v4.npz`.** 1,750,519 new positions from 111,245 games that started from the backward and mid-late boards.
  Against net_v3, 1,200 games each: 52.4% +/- 2.1% (equal nodes) and 55.2% +/- 2.0% (equal time) at 5,000 nodes; second match with new positions at
  10,000 nodes: 53.0% +/- 2.0% and 54.1% +/- 1.9%.
- **Round 7 adopted as `engine/net_v5.npz`, with 192 instead of 128 hidden values.** 7,970,155 new positions from 456,706 games. At equal time it scored
  53.9% +/- 1.6% against `net_v4`, and 55.3% +/- 1.7% in a second match with new openings. A 128-wide network from the same data also won both
  (54.4% and 53.0%). Against each other the wider one scored 51.2% +/- 1.7% at equal time, too close to call; it was chosen for its better results at
  equal nodes (56.4% against 53.5%). It searches about 7 to 10% fewer positions per second.
