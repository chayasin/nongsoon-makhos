# Pipeline Workflows

> First version, kept as it was. Replaced by [architecture](../../engineering/architecture.md).

> Version 0.1. File names are the old ones; see [architecture](../../engineering/architecture.md) for today's.

This document maps the critical paths and execution flows across the `thai-checker-ai` system.

## 1. System Architecture Topology

The high-level interaction between the Web Client, FastAPI backend, and PyTorch mathematical models.

```mermaid
flowchart TD
    subgraph Data Layer
        P[data/games_of_people/*.txt] --> |pgn_parser| B(train/behavioral_cloning.py)
        R[(Replay Buffer)] --> T
    end

    subgraph Execution & RL
        B --> |CrossEntropyLoss| C{networks that imitate a player}
        P -.-> |Seeded Random Boards| SP
        T(train/train.py) <--> |Optimizes Value & Policy| A{models/makhos_iter_*.pt}
        SP(train/selfplay.py) --> R
        A[models/makhos_iter_*.pt] --> |Simulates Games| SP
        C -.-> |Initializes| A
    end

    subgraph Core Engine & Search
        E(engine/makhos.py) --> EV(rl_env/makhos_env.py)
        EV --> M(train/mcts.py)
        M --> F[api/main.py]
        A --> M
        C --> M
    end

    subgraph Frontend Client
        F <--> |REST/JSON Endpoint| W[webapp/app.js]
    end
```

---

## 2. Dynamic API Inference Pipeline

The critical path map for mapping user interaction dynamically into different play styles (bypassing MCTS vs deep searches).

```mermaid
sequenceDiagram
    participant UI as WebApp Client
    participant Router as API Server (main.py)
    participant MCTS as MCTS Evaluator
    participant Model as PyTorch (MakhosNet)

    UI->>Router: POST /ai-move (model_name, num_simulations, temp)
    
    alt Model not in loaded_models cache
        Router->>Model: torch.load(model_path, CPU)
        Model-->>Router: Store model parameter reference
    end
    
    alt num_simulations <= 1 (Cloned Master Logic)
        Router->>Model: Forward Pass(obs)
        Model-->>Router: Policy Logits + Value
        Router->>Router: Map max(Policy * legal_mask) as best_action
    else Deep Search (AlphaZero Engine)
        Router->>MCTS: Instantiate Tree(model, N simulations)
        MCTS->>Model: Evaluate Leaf Nodes repeatedly
        Model-->>MCTS: Return Values
        MCTS-->>Router: Final Action Probabilities
        Router->>Router: Choose action via argmax()
    end
    
    Router->>UI: Return updated board state

```
