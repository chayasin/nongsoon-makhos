# 12. ทิ้งร่ม for Trickster

- **Question:** What is a ทิ้งร่ม, and can Trickster find it?
- **Answer:** A sacrifice that lets them capture into a king which we then take. Found by playing out the captures.
- **Status:** in use
- **Topic:** Trickster and beauty
- **Code:** `makhos/play/umbrella.py`, `make_puzzles.py`
- **Search:** umbrella, rom, shot, grand finale, puzzles, ทิ้งร่ม, หมากกล

**Request (user):** find and train on the ทิ้งร่ม technique specifically, and use it in Trickster.

## Meaning
Corrected by the user: ทิ้งร่ม is a sacrifice that lets the opponent **capture into a king**, after which we **take that king back**. Other sacrifices are not ร่ม.
A new king stands on the edge row, where it cannot be jumped, so a second offer normally has to pull it out first.

- `play/umbrella.py find_rom()`: the real ทิ้งร่ม. Counted only if we lose nothing overall.
- `play/umbrella.py find()`: a "shot": give a piece, take two or more back in one move. The first version of this task wrongly called this a ทิ้งร่ม.
  Log entries before the correction, and the `soon()` network, are about shots.

## Steps
1. Find them in self-play positions, and check with a deep search how often they are sound.
2. Train a small network that says how likely such a chance is soon, for steering towards one. Keep it only if it predicts held-out games well.
3. Let Trickster play and steer to them within its limits; measure how often it does and its score against Master.

## Log
- Finder on 28,500 self-play positions, checked at 50,000 nodes: 403 chances (1.41%); best move in 67%, within 20 points of the best in 78%.
  Most give one man and take two; 38 of 403 take three. Trickster ignored the one-man kind until now.
- `train/umbrella.py` learns to see them coming (6 recorded positions ahead), split by game for the test.
- Predictor: 23,444 games, 841,764 positions, tested on held-out games. AUC 0.79 for either side (piece count alone 0.66). A chance follows
  in 4.4% of positions on average and in 17% of the tenth it rates highest (`results/umbrella_net.txt`). Labels count every chance the finder
  sees, not only those a deep search approves. Available as `play/umbrella.py soon()`; whether it helps Trickster in play is still to be measured.
- The user saw Trickster avoid one in a live game. They were right: +124 against +8 for the move played, in a deeper search. Causes: the engine
  of that series valued the quiet move at +77 (at 50,000 nodes it did find the sacrifice), and the style did not count a ทิ้งร่ม that is one piece down at most.
  In two games it passed up 2 that were better. `engine/alphabeta.py` (now selective search + `net_v3`) finds both; they are in `tests/test_quick_wins.py`.
- **Correction.** `find_rom()` on 29,760 self-play positions: 186 with a ทิ้งร่ม (0.6%); best move in 75 (40%), within 20 points of the best in 89 (48%).
  In live games Trickster had played three without looking for them.

## Grand finales
The user saw a missed capture of five in a live game: two forced sacrifices in a row, then four or five pieces in one move. Trickster had
found it only as a "combination" of two pieces and preferred a smaller shot. `find_grand()` looks at up to four offers in a row, takes the opponent's best
defence, and counts the largest single capture (at least three pieces). It exists in 0.45% of self-play positions and takes 2 ms on average. Trickster and
Risky prefer the largest one, and steer towards them.

Against Master (50,000 nodes) Trickster with grand finales scored 47.5% +/- 3.8%; it was 49.4% +/- 4.5% before, so no clear change.

## Longest winning chain first
`find_chains()` in `play/chains.py` finds quiet moves that start a forced series of sacrifices ending in a proven win of the endgame table. Trickster and
Risky always play the one that gives the most pieces, even when the search does not see its end. Chains of two or more exist in 5% of self-play positions
with more than five pieces, chains of three or more in 2.6%. Trickster took the longest one in all 253 positions tested.

## Puzzles
`webapp/puzzles.html` has 32 puzzles made from the chains by `scripts/make_puzzles.py`. Each has one winning first move, and the file holds the solution.
`tests/test_puzzles.py` replays every solution.
