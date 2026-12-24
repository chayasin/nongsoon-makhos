# Task 4: train the new base model

**Owns:** `train/train.py`, `train/mcts.py`, `train/selfplay.py`, `train/curriculum.py`, `scripts/`.

1. Use fast self-play and the new network in the training loop.
2. Gate: a new model replaces the best one only after beating it in `scripts/evaluate.py` from openings and middle games.
3. Try a 5-piece tablebase (about 206 million entries).
4. Run the long training, then retune the style limits on the stronger model.

## Log
