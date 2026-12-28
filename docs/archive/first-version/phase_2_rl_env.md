# Phase 2: RL Trainning AI Environment

> First version, kept as it was. Replaced by [training](../../model/training.md).

## Description
Convert the python core engine into a standard format that reinforcement learning libraries can interface with.

## Sub-tasks
1. **Environment Wrapper (`env/makhos_env.py`)**
   - Inherit from `gymnasium.Env` or `pettingzoo` (since it's multi-agent).
   - Multi-agent turn-based implementation.
2. **State & Action Representation**
   - *State*: Vector showing Player 1 pieces (-1, -2 for men, king) and Player 2 pieces (1, 2) and empty (0).
   - *Action*: Discrete action space. Given 32 squares, a move can be defined as `(from_sq, to_sq)`. Action space size = 32 * 32 = 1024 (masked dynamically for illegal moves).
3. **Rewards**
   - +1 for win, -1 for loss, 0 for draw.
   - Optional: small intermediate rewards for captures (to aid early training).
