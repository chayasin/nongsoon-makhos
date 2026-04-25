# Makhos (Thai Checkers) AlphaZero Engine

## 🎯 System Overview
A complete AlphaZero-based Reinforcement Learning system mapped strictly for Thai Checkers (Makhos). Features custom PyTorch C-compiled environments, Monte Carlo Tree Search, and API-driven Behavioral Cloning.

- **Frontend**: Vite-based static web architecture.
- **Backend API**: FastAPI serving dynamic tensor checkpoints.
- **Engine**: 1D Tensor mapped `(1024,)` discrete action space for forced jumping rules.

For a detailed visual graph of data ingestion and MCTS pipelines, see [`docs/pipeline_flow.md`](docs/pipeline_flow.md).
For granular tensor architecture and core module mappings, see [`docs/architecture.md`](docs/architecture.md).

## 🚀 Execution Directives

> [!IMPORTANT]
> The Backend API maps memory heavily depending on the `.pt` models in `models/`. Run with Python 3.10+.

- **Backend API Server**: 
  ```bash
  uvicorn api.main:app --reload
  ```
- **Frontend App Server**: 
  ```bash
  cd webapp/ && python3 -m http.server 1010
  ```
- **AlphaZero Infinite Self-Play Loop**: 
  ```bash
  python3 run_1000_games.py
  ```
- **Behavioral Cloning (PlayOK Datasets)**: 
  ```bash
  python3 -m train.behavioral_cloning
  ```

## 📚 Documentation Topology

| Directory | Scope |
| :--- | :--- |
| `docs/` | System diagrams, pipeline flows, token-efficient tensor architecture. |
| `phases/` | Granular breakdown of project milestones, RL optimization theory, and API styling. |
| `task.md` | Active to-do list mapping against the phases. |
