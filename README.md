# Makhos (Thai Checkers) AlphaZero Engine

## 🎯 System Overview
A complete AlphaZero-based Reinforcement Learning system engineered for Thai Checkers (Makhos). Features custom PyTorch C-compiled environments, Monte Carlo Tree Search, and API-driven Behavioral Cloning.

- **Frontend**: Vite-based static web architecture.
- **Backend API**: FastAPI serving dynamic tensor checkpoints.
- **Engine**: 1D Tensor mapped `(1024,)` discrete action space for forced jumping rules.

> [!TIP]
> **Developers & AI Agents:** Before editing code or running pipelines, strictly refer to the [`docs/workflow.md`](docs/workflow.md) for local execution environments and the [`docs/debug_history.md`](docs/debug_history.md) for past pitfalls.

---

## 🚀 Quick Execution Directives

Ensure you are operating within the `venv/` virtual environment, not the `rl_env/` Reinforcement Learning directory!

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
  python3 scripts/run_1000_games.py
  ```

---

## 📚 Documentation Topology

| Directory | Scope |
| :--- | :--- |
| [`docs/workflow.md`](docs/workflow.md) | Start here. Contains AI pipelines, server execution, and tests. |
| [`docs/debug_history.md`](docs/debug_history.md) | Known issues, parsing bugs, and hardware fixes. |
| [`docs/architecture.md`](docs/architecture.md) | Granular tensor shapes, arrays, and core module logic. |
| [`docs/pipeline_flow.md`](docs/pipeline_flow.md) | Visual Mermaid diagrams for data ingestion and MCTS trees. |
| `phases/` | Historical milestones and the origin timeline of the codebase. |
