# Phase 4: Play Style Training

> First version, kept as it was. Replaced by [styles](../../model/styles.md).

## Description
Train specific models to mimic human styles or particular play heuristics (aggressive, defensive, trap-oriented).

## Sub-tasks
1. **Behavioral Cloning (Option A)**
   - Collect PGN/match records of specific players playing Thai Checkers.
   - Standardize into state-action pairs.
   - Run supervised learning to predict player moves.
2. **Reward Shaping (Option B)**
   - Formulate new reward structures in RL.
   - Aggressive: +reward for forward movement or entering opponent half.
   - Defensive: +reward for keeping kings in back rows.
3. **Integration (`api/models.py`)**
   - Expose endpoints to load different model weights (`aggressive.pt`, `mcts_master.pt`).
   - Web interface dropdown to "Select Opponent Style".
