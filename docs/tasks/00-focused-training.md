# Task 0: exact endgames and middle-game starts

## Built
- `engine/tablebase.py`: exact results for all 6.4 million positions with 2-4 pieces (ignores the 50-ply draw rule). Rebuild: `python -m engine.tablebase` (about 20 s).
- `train/curriculum.py`: exact endgame samples and a book of about 26,000 frequent 8-13 piece boards.
- `scripts/run_focused.py`, `scripts/evaluate.py`, `tests/test_tablebase.py` (3 tests pass).

## Results
- Endgame accuracy, network alone, 6,000 held-out positions balanced between win/draw/loss:
  `iter_162` result 54.8%, move 82.8%; `iter_169` result 69.9%, move 83.3%.
- Result accuracy has levelled off near 70%, which suggests the current network is a limit.
- `iter_171` against `iter_162`, 100 games per phase, 40 simulations (`results/eval_162_vs_171.txt`):
  openings 66.0% +/- 8.0% (47 wins, 38 draws, 15 losses); middle game 56.5% +/- 6.2% (40 wins, 33 draws, 27 losses).
- Endgame, network alone: result 54.8% -> 69.8%; move choice 82.8% -> 82.8%, no improvement.
- `iter_172` is the final checkpoint but was not the one matched: the wait condition also accepted 171.

## Known gaps
- The book comes from the model's own games because `data/playok` is missing on this PC.
- The old replay buffer was missing too, so it was restarted with 300 extra games.
