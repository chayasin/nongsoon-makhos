# 🐛 Debugging History & Known Edge Cases

> First version, kept as it was. Replaced by the [lab notes](../../lab-notes/README.md); these faults are fixed.

This document archives past debugging efforts to provide AI context and prevent recurring issues.

## 1. Hardware Acceleration (CUDA vs MPS)
**Issue:** The project was initially hardcoded to only bind to Apple Silicon (`mps`). If executed on a Windows machine with an Nvidia GPU, it defaulted to the `cpu`, crippling training speeds.
**Fix:** `DEVICE` assignments in `train.py` and `behavioral_cloning.py` were updated to actively poll for `cuda` before falling back to `mps` and `cpu`.

## 2. Directory Naming Confusion (`env` vs `venv`)
**Issue:** Having the Reinforcement Learning environment mapped to `env/` caused severe namespace and conceptual confusion with the Python virtual environment `venv/`.
**Fix:** The environment was renamed to `rl_env/` and all absolute imports (`from rl_env.makhos_env import MakhosEnv`) were refactored.

## 4. API Silent Model Load Failure
**Issue:** If `torch.load()` failed in `api/main.py` (e.g. missing or corrupt `.pt` file), the server silently fell back to a random move and returned HTTP 200 — making it impossible to distinguish a broken model from a working one.
**Fix:** The `except` block now raises `HTTPException(status_code=500)` with the error detail so the frontend receives a clear failure signal.

## 5. `is_game_over()` Double-Call in `/state`
**Issue:** `api/main.py`'s `get_state()` called `game_state.is_game_over()` twice (once for `is_game_over` field, once for `winner`), executing the termination check redundantly on every state poll.
**Fix:** Result is now unpacked once: `is_over, winner = game_state.is_game_over()`.

## 6. `idx_to_coord()` Dead Code
**Issue:** `rl_env/makhos_env.py`'s `idx_to_coord()` contained 10 lines of dead computation and stale comments above the correct formula on the final line. The function returned the right value, but any future editor who modified the early lines would silently introduce a coordinate bug.
**Fix:** Stripped to the single correct formula: `c = (idx % 4) * 2 + (1 if r % 2 == 0 else 0)`.

## 7. Regex Fragility in Model Filename Parsing
**Issue:** Both `api/main.py` (`/models` sort) and `train/train.py` (resume detection) used `re.findall(r'\d+', filename)[0]` to extract the iteration number. This grabs the **first** digit group in the string, which can be the wrong number for filenames like `makhos_v2_iter_10.pt`.
**Fix:** Both now use anchored patterns (`iter_(\d+)` / `iter_(\d+)\.pt$`) that match the correct capture group regardless of other digits in the filename.

## 3. Reading game files
**Issue:** `train/pgn_parser.py` occasionally fails on highly specific multi-jump capture strings.
**Workaround:** `scripts/debug_cloning.py` was created to linearly iterate through the `data/games_of_people/*.txt` database and isolate exactly which strings desync from the `engine/makhos.py` move generator logic. This script should be used whenever new datasets are added to `data/games_of_people/`.

## 8. Long King Slides Counted as Captures
**Issue:** `make_move()` in `engine/makhos.py` treated any king slide of two or more rows as a capture, which reset the draw counter and the repetition history. King endgames could go on far past the draw rules.
**Fix:** A move now counts as a capture only if it jumps over a piece. Covered by `test_long_king_slide_is_not_a_capture`. Checkpoints up to `iter_172` were trained under the old behaviour.
