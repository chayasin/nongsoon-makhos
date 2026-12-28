# Phase 3: Self-Play AI

> First version, kept as it was. Replaced by [training](../../model/training.md).

## Description
Train the AI from zero knowledge using self-reinforcement play.

## Sub-tasks
1. **Model Architecture (`models/net.py`)**
   - Given 8x8 spatial inputs, use a Convolutional Neural Network (CNN) or a straightforward Multi-Layer Perceptron (MLP) for 32-vector input.
   - Dual-head output: Value Head (evaluates state [-1, 1]) and Policy Head (probability distribution over 1024 possible actions).
2. **Self-Play Loop (`train/selfplay.py`)**
   - Implement MCTS (Monte Carlo Tree Search) guided by the Neural Network (AlphaZero style) OR use PPO.
   - Save replay buffers (State, Policy, Reward).
3. **Training Loop (`train/train.py`)**
   - PyTorch setup.
   - Run batches of experiences through the network to update weights.
   - Save `.pt` or `onnx` models.
