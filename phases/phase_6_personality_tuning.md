# Phase 6: Personality Style Fine-Tuning

## System Goal
Provide end-users with the ability to dynamically hot-swap the specific neural network "brain" actively deciding moves within the web App. This fulfills the objective of creating a dynamic AI that can play like a human master (Behavioral Clone) or an absolute calculating machine (Iterative AlphaZero).

## Architectural Pipeline
- **Memory Optimization (`api/main.py`)**: 
  We load the `.pt` weights completely natively into CPU RAM via the `loaded_models` dictionary. This bypasses disastrous disk I/O bottlenecks and safeguards background GPU training hardware during evaluation.

- **Web Client Configuration (`webapp/index.html & app.js`)**: 
  The DOM dynamically queries the FastAPI `/models` endpoint at boot resulting in a `<select>` dropdown populated systematically by all historical epochs (`makhos_iter_*.pt`) and explicit clones (`makhos_cloned_*.pt`).

- **MCTS Bypass Logic**:
  If a user desires to play against the "pure intuition" of an AI (i.e. to analyze how a human grandmaster would immediately react without calculating ahead mechanically), we expose the `MCTS Simulations` toggle.
  - Setting `simulations <= 1` totally circumvents the tree mapping (`train/mcts.py`) routing the `(32,)` vector directly through `MakhosNet` and outputting the raw max probable `Policy`, perfectly cloning human style!
