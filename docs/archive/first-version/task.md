# Task: Add C_PUCT to AI Params

> First version, kept as it was. Replaced by [training](../../model/training.md).

- [x] Update `api/main.py` `AIMoveRequest` model to accept `c_puct: float = 1.5`
- [x] Update MCTS invocation in `api/main.py` to route `c_puct`
- [x] Add `c_puct` numerical input constraint field in `webapp/index.html`
- [x] Read `c_puct` values and submit via POST payload inside `webapp/app.js` 
