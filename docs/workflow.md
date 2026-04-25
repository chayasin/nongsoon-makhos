# 🛠️ AI & Developer Workflow Guide

This document maps out the operational workflow for interacting with, training, and testing the `thai-checker-ai` engine.

## 1. Project Initialization & Setup
Always use the Python virtual environment (`venv/`) to avoid dependency pollution. Do NOT confuse `venv/` with `rl_env/` (which contains the mathematical Gym environments).

```bash
source venv/bin/activate
pip install -r requirements.txt
```

## 2. Training the Neural Network (AlphaZero)

### Self-Play Generation
The core loop that runs the MCTS and generates replay buffers.
```bash
python scripts/run_1000_games.py
```
> [!NOTE]
> Ensure your machine supports CUDA or MPS. The engine will automatically detect and bind to hardware accelerators. See `train/train.py`.

### Behavioral Cloning (Human Grandmaster Mimicry)
Used to jump-start the AlphaZero brain using the text files in `data/playok/`.
```bash
python -m train.behavioral_cloning
```

## 3. Testing & Validation

Run the PyTest suite to ensure the environment space logic (`rl_env/makhos_env.py`) and capture paths (`engine/makhos.py`) function correctly.
```bash
pytest tests/
```

To debug visual interactions or PlayOK parsing directly on the CLI without instantiating PyTorch models:
```bash
python scripts/debug.py
```

## 4. Serving the API & Web App

The project operates on a split-server architecture.

**Backend Engine (Terminal 1):**
```bash
uvicorn api.main:app --reload
```

**Frontend Client (Terminal 2):**
```bash
cd webapp/
python -m http.server 1010
```
