# Phase 5: AlphaGo Ascension (RL Self-Play)

> First version, kept as it was. Replaced by [training](../../model/training.md).

## System Goal
Bridge the gap between raw human Opening heuristics and flawless Late-Game Machine calculation. 

## Architectural Pipeline
- **Value Head Delusion**: Mathematical blindness in late-game MCTS simulation where the Network hallucinated random game-over evaluations.
- **The AlphaZero Cure**: We successfully iterated over 130 epochs (`makhos_iter_130.pt`), generating thousands of highly complex late-game scenarios and computing exact mathematical outcomes back into the Value head!
- **Arena Evaluation**: To explicitly prove the Value Matrix has been cured, we isolate `Iter_1` vs `Iter_130` in an offline 10-match deathmatch to empirically measure computational dominance in the late-game phase.

## Late-Game Execution Algorithms
- **Threefold Repetition**: `MakhosState` tracks dictionary hashes of geometry positions. The second a physical coordinate state loops 3 times (aimless king shuffling), the Engine mathematically terminates the game as a Draw `0`. This forces PyTorch to execute complex corner-traps before running out of time.
- **Fuzzy Adaptive Temperature (`train/selfplay.py`)**: Dynamically shifts MCTS calculation spread. If Piece Count `>= 12` (Opening), temperature is `1.0`. By the time Pieces `< 8` (Late/Endgame), temperature tightly bounds to `0.1`, forcing absolute flawless trap execution.
- **Dual-Pipeline Seeding (`train.py`)**: Automatically randomly selects between generating entirely hollow games (pure mathematical creativity) or aggressively fast-forwarding an engine using Grandmaster match openings `get_random_seeded_env` to force the GPU to exclusively spend cycles evaluating dense late-game logic trees.
