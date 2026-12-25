# Phase 4.5: Behavioral Cloning

## System Goal
Construct a Supervised Learning mechanism to aggressively jumpstart PyTorch Policy intuitions using a raw `.txt` dataset of human grandmasters.

## Pipeline Integration
- **`data/playok/*.txt`**: A repository of PGN match histories (Format: `25-22 8-11`).
- **`train/pgn_parser.py`**:
  - `Result Filter`: Restricts evaluation exclusively to the games where a player explicitly won (no Draws).
  - `ELO Filter`: Drops games where the Winner scored `< 1350` to safeguard PyTorch from amateur blunders.
  - `Perspective Flipper`: Mathematically inverses absolute moves to ensure Network targets match colorblind parameters.
- **`train/behavioral_cloning.py`**:
  - Sets PyTorch `Adam(lr=0.005)`.
  - Calculates `CrossEntropyLoss` directly against the human expert `1024_Action_Index`.
  - Dynamically builds unique Neural Network parameter sets targeted to individual player biographies (`cloned_ssppsp.pt`).
