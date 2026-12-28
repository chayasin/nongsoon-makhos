# 04. Train the new base model

- **Question:** Can the fast games and the new network be joined into one training loop?
- **Answer:** Never finished: the search engine made it unnecessary.
- **Status:** dropped
- **Topic:** Network and training
- **Code:** none
- **Search:** training loop, first approach

1. Use fast self-play and the new network in the training loop.
2. Gate: a new model replaces the best one only after beating it in `scripts/evaluate.py` from openings and middle games.
3. Try a 5-piece tablebase (about 206 million entries).
4. Run the long training, then retune the style limits on the stronger model.

## Log
