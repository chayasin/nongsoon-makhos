# Architecture

Which file does what. For how and why, read the [study guide](README.md).

```mermaid
flowchart LR
    W[webapp/] <-->|HTTP, cookie| A[api/main.py]
    A --> G[api/games.py<br>one game per visitor]
    A -->|one at a time| S[api/search.py<br>search process]
    S --> P[play/styles.py]
    P --> E[engine/alphabeta.py]
    E --> T[engine/tablebase.py<br>rules and exact endgames]
    S -->|without a style, and for Explorer| N[models/ networks]
    N --- M[train/mcts.py]
```

## Shared formats

- **Game board:** 8x8 lists. 0 empty, 1 / 2 man / king of player 1 (red, moves up), -1 / -2 the same for player 2.
- **Vector:** 32 dark squares as int8, always seen by the side to move, which moves up. For player 2 the board is turned round.
- **Action:** `source * 32 + target` in that view, 0 to 1023. Different capture paths can share an action.
- **Move:** list of squares `[(row, column), ...]`, one for each landing place.
- **Score:** hundredths of a man for the side to move. Beyond +/-15,000 the result is proven.

## Rules and engine

- **`engine/makhos.py`:** the reference for the rules, in plain Python. Capturing is compulsory, with a free choice of path.
  Draws after 50 moves in a row without a capture or a man's move, or when a position occurs three times.
- **`engine/tablebase.py`:** fast compiled rules, and exact results for every position with 2 to 5 pieces (145 million). Ignores the draw rules.
- **`engine/alphabeta.py`:** the main player. Deepens step by step up to a node limit, remembers positions, follows captures to the end
  and uses the exact endgames. `search()` finds the best move; `analyse()` scores all moves, about one ply less deep.
  - Evaluation: piece values per square (`eval_v1.npy`) plus a small network (`net_v5.npz`, 128 inputs), run on the CPU.
  - It does not know the 50-move rule and treats the first repetition as a draw.
  - One engine object can run only one search at a time.
- `net_v1.npz` to `net_v4.npz` are earlier networks, kept for comparison.

## Play styles

- **`play/styles.py`:** `choose(state, style, engine, nodes)`. Finds the strongest move, then lets a style play a move it likes better if a
  search of similar depth allows it. The limits are win chances, `1 / (1 + exp(-score / 40))`. A proven win is only swapped for another proven win
  within 50 plies. With 5 pieces or fewer results are exact: no style gives a win or a draw away, but Trickster and Annoying may win with a sacrifice, and every style sets traps in drawn positions.
- **`play/sacrifice.py`:** follows the forced captures after a move and tells exchange, sacrifice, combination and loss apart.
- **`play/umbrella.py`, `play/sen.py`, `play/chains.py`:** find ทิ้งร่ม, shots, grand finales, เซ่น and proven chains of sacrifices ([guide](sacrifices.md)).
- **`play/skill.py`:** how well the player is doing, for Rival.
- **`play/match.py`:** matches of the styles against Master, and the calibration of the win chance.

## Web server

- **`api/main.py`:** the routes. Only the files of `webapp/` present at the start are served, by exact name; no request is turned into a file path.
- **`api/games.py`:** games in memory, found by a random key in an HttpOnly cookie. Limits per server and per address.
- **`api/search.py`:** a second process that owns the engine and the networks. The compiled search holds Python's global lock, so in the web server
  itself it would stall everybody. Searches run in order of arrival, one waiting per game. If the process dies, the next search gets a new one.
- **`api/limits.py`:** limits the size and duration of a request and sets the security headers.

| Request | Answer |
|---|---|
| `GET /state` | The visitor's game: `board`, `current_player`, `is_game_over`, `winner`, `legal_moves`, `last_move`. Starts one if needed |
| `POST /reset` (or `GET`) | A new game |
| `POST /move` `{"move": [[6,1],[5,0]]}` | The game after the move |
| `POST /ai-move` `{"style", "nodes", "player"}` | The game after the AI's move, and `ai`: reason, score, win chance, sacrifice |
| `POST /ai-move` `{"model_name", "num_simulations", "temperature", "c_puct"}` | Same, played by a network with its own search and without `ai`. With 0 or 1 simulations: the network alone |
| `GET /styles`, `GET /models` | What can be chosen |

Errors: 400 illegal move, 404 no game, 409 not now (AI thinking, wrong side, game over), 408 / 413 slow or large request, 422 bad values,
503 too busy (with `Retry-After`) or no endgame table.

## Networks and training

- **`models/net.py`** (`MakhosNet`) and **`models/resnet.py`** (`MakhosResNet`, sees the board as 8x8): 32 numbers in, 1024 policy logits and a value out.
  Load any checkpoint with `models/loader.py`. They are far weaker than the engine; Explorer uses one to learn which moves are usual.
- **`rl_env/makhos_env.py`** and **`train/mcts.py`:** environment and network-guided search (PUCT).
- **`train/fast_search.py`, `train/fast_selfplay.py`:** the same search for many games at once on the GPU. Not yet part of `train/train.py`.
- **`train/nnue.py`, `train/tune_eval.py`:** learn the engine's evaluation from its own games ([guide](training.md)).
- **`train/backward.py`, `train/midlate.py`, `train/blind_spots.py`:** choose the positions from which those games start.
- **`train/distill.py`:** teaches a network from the engine and the exact endgames.
- **`train/curriculum.py`:** endgame samples and frequent middle-game positions as starting points.
- **`train/train.py`, `train/selfplay.py`:** the first version's self-play loop.
