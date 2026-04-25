import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from train.train import run_training_pipeline

if __name__ == "__main__":
    # For an overnight run (8 hours), 10 iterations is too small! (It will finish in an hour)
    # 50 iterations gives it 5,000 games, guaranteeing your MAC works hard all night!
    # seed_probability allows the parameterization of seeded games vs empty start games.
    # 0.0 means 100% empty boards (pure creativity).
    # 1.0 means 100% seeded boards (PlayOK Opening Book).
    run_training_pipeline(iterations=5, games_per_iteration=100, seed_probability=0.1)
