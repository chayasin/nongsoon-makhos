# Phase 3.5: Advanced Reinforcement Learning 

> First version, kept as it was. Replaced by [training](../../model/training.md).

## Description
Take the baseline AlphaZero architecture and implement professional training optimizations to mimic production clusters locally.

## Sub-tasks
1. **Dirichlet Noise via `train/mcts.py`**
   - Import NumPy's random dirichlet distribution arrays.
   - Inject noise strictly at the root level during simulation so exploration parameters are occasionally violated securely.
2. **Experience Replay Buffer (`train/buffer.py`)**
   - Create a disk-backed deque structure limiting storage to 50,000 maximum historical moves.
   - Prevent Catastrophic Forgetting.
3. **Multiprocessing Game Generator (`train/train.py`)**
   - Import `concurrent.futures`.
   - Wrap the clone env instantiation and model evaluation inside a Thread/Process Pool so it generates N discrete trees simultaneously.
4. **LR Decay Optimizer**
   - Implement `torch.optim.lr_scheduler` in the Adam matrix.
