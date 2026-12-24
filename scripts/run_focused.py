"""
Continue training with extra weight on the middle game and exact endgames.

    python scripts/run_focused.py [iterations]
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from train.train import run_training_pipeline

if __name__ == "__main__":
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    # Half the games start from frequent middle-game boards, the rest from the normal opening.
    # Warm-up games stop the first iterations overfitting when there is no replay buffer yet.
    run_training_pipeline(iterations=iterations, games_per_iteration=100, seed_probability=0.0,
                          midgame_probability=0.5, endgame_positions=10000, warmup_games=300)
