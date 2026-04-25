# Technical Architecture Registry

## 1. Tensors & Mathematical Environments

### `engine/makhos.py`
- **State Matrix**: 2D `8x8` integer board. 
  - `0` = Empty, `1` = P1 Man, `2` = P1 King, `-1` = P2 Man, `-2` = P2 King.
- **Threefold Repetition**: Utilizes `state_history` hashing to instantly draw aimless King-shuffling.
- **Move Generation**: Implements strict Makhos forced-capture logic natively without Neural Network bias.

### `rl_env/makhos_env.py`
- **Observation Space `(32,)`**: 1D Box vector flattened from valid dark squares.
- **Perspective Flip**: `_get_perspective_board()` computationally flips the board geometry for P2 so the `MakhosNet` always predicts `(action, value)` strictly moving "bottom to top" (Red's perspective).
- **Action Space `(1024,)`**: Discrete mapping encoded as `source_idx * 32 + target_idx`.

### `models/net.py`
- **MakhosNet**: 
  - Inputs: `(Batch, 32)`
  - Output A: `Policy` `(Batch, 1024)` categorical logits mapping directly to Action Space.
  - Output B: `Value` `(Batch, 1)` contiguous bounded probability via `Tanh [-1 to 1]`.

---

## 2. Core Logic & Control Algorithms

### `train/mcts.py`
- Action selection algorithm bridging Neural Network evaluation and node discovery.
- Uses **PUCT** (Predictor Upper Confidence Limit for Trees).
- **Dirichlet Exploration**: Noise natively injected into `root` node prior to tree expansion for rigorous self-play variability.

### `train/selfplay.py`
- **Fuzzy Adaptive Temperature**: Dynamically toggles MCTS creativity based on a hybrid constraint of `Turn Count` and `Piece Count` on the board.
- **Dual Pipeline Generation**: Probabilistically executes self-play from either completely empty boards or instantly fast-forwards into Grandmaster Opening Books via PlayOK seeding.

### `train/arena.py`
- **Mathematical Sandbox**: Runs offline evaluation iterations (`Iter_A` vs `Iter_B`) to empirically guarantee Value matrix improvement without GUI inference.

### `api/main.py`
- **Inference Router**: Handles Python-to-Web interactions.
- **Caching**: Generates `loaded_models` dictionary to prevent disk I/O bottlenecks when swapping `.pt` parameters.
- **Bypass Mode**: If MCTS simulations `<= 1`, it cleanly bypasses tree building and directly spits out raw PyTorch Policy maximums (used for raw Behavioral Cloning demonstration).

---

## 3. Development & Debug Artifacts

> [!NOTE]
> The root directory contains offline scripts used exclusively for debugging coordinate systems and clone viability.

- **`debug.py`**: Verifies absolute PlayOK PGN coordinate translations against `engine/makhos.py` valid arrays.
- **`debug_cloning.py`**: Runs thousands of PlayOK histories completely linearly against `get_1024_action` to isolate translation fail states without polluting PyTorch trainers.
