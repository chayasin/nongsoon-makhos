# Architecture

How the parts fit together. For how and why, read the [guides](../README.md).

## Where things are

```
makhos/              the Python package
  engine/            strength: rules, exact endgames, search, weights; rust.py runs the Rust engine in place of the Python one
  play/              fun: sacrifices, chains, styles, taste
  learn/             training: games, positions, networks, an opening book
  measure/           matches and counts: is the new version really better?
  web/               the local web page: server, search process, and the page in static/
  neural/            the first approach (AlphaZero-style networks), kept apart
engine/              the Rust engine: as a program for training and matches, and for the browser; checks against Python
  web/               its two builds as WebAssembly, the network, and what a page needs to use them
models/              the few networks kept of the first approach, see models/README.md
tests/               one file per topic
docs/                see docs/README.md
data/                games, tables, networks in training; made on your computer, not in git
```

One line for each file: [code map](code-map.md).

**The search exists twice on purpose.** `makhos/engine/alphabeta.py` is the readable reference; `engine/src/` is the same search in Rust, several times as fast. `engine/*_check.py` and `tests/test_native.py` compare them.
A change to how he chooses moves goes into `makhos/play/styles.py` first, then into `engine/src/style.rs`.

Each folder only needs the ones above it: `engine` stands alone, `play` uses `engine`, and `learn`, `measure` and `web` use both. Two exceptions: Explorer needs a network
from `neural` to know which moves are usual, and `measure` can load networks as opponents.

Run every tool from the project folder as a module, for example `python -m makhos.measure.fun`. `--help` lists the options.
Set the environment variable `MAKHOS_DATA` to keep `data/` somewhere else.

```mermaid
flowchart LR
    W[makhos/web/static/] <-->|HTTP, cookie| A[makhos/web/server.py]
    A --> G[makhos/web/games.py<br>one game per visitor]
    A -->|one at a time| S[makhos/web/search.py<br>search process]
    S --> P[makhos/play/styles.py]
    P --> E[makhos/engine/alphabeta.py]
    E --> T[makhos/engine/tablebase.py<br>rules and exact endgames]
    S -->|without a style, and for Explorer| N[networks in models/]
    N --- M[makhos/neural/mcts.py]
```

## Shared formats

- **Game board:** 8x8 lists. 0 empty, 1 / 2 man / king of player 1 (red, moves up), -1 / -2 the same for player 2.
- **Vector:** 32 dark squares as int8, always seen by the side to move, which moves up. For player 2 the board is turned round.
- **Action:** `source * 32 + target` in that view, 0 to 1023. Different capture paths can share an action.
- **Move:** list of squares `[(row, column), ...]`, one for each landing place.
- **Score:** hundredths of a man for the side to move. Beyond +/-15,000 the result is proven.

## Rules and engine

- **`makhos/engine/rules.py`:** the reference for the rules, in plain Python. Capturing is compulsory, with a free choice of path.
  Draws after 50 moves in a row without a capture or a man's move, or when a position occurs three times.
- **`makhos/engine/tablebase.py`:** fast compiled rules, and exact results for every position with 2 to 5 pieces (145 million). Ignores the draw rules.
- **`makhos/engine/alphabeta.py`:** the main player. Deepens step by step up to a node limit, remembers positions, follows captures to the end
  and uses the exact endgames. `search()` finds the best move; `analyse()` scores all moves, about one ply less deep.
  - Evaluation: piece values per square (`eval_v1.npy`) plus a small network (`net_v6.npz`, 128 inputs), run on the CPU.
  - It does not know the 50-move rule and treats the first repetition as a draw.
  - One engine object can run only one search at a time.
- `net_v1.npz` to `net_v4.npz` are earlier networks, kept for comparison.

## Play styles

- **`makhos/play/styles.py`:** `choose(state, style, engine, nodes)`. Finds the strongest move, then lets a style play a move it likes better if a
  search of similar depth allows it. The limits are win chances, `1 / (1 + exp(-score / 40))`. A proven win is only swapped for another proven win
  within 50 plies. With 5 pieces or fewer results are exact: no style gives a win or a draw away, but Trickster and Annoying may win with a sacrifice, and every style sets traps in drawn positions.
- **`makhos/play/sacrifice.py`:** follows the forced captures after a move and tells exchange, sacrifice, combination and loss apart.
- **`makhos/play/umbrella.py`, `makhos/play/sen.py`, `makhos/play/chains.py`:** find ทิ้งร่ม, shots, grand finales, เซ่น and proven chains of sacrifices ([guide](../model/sacrifices.md)).
- **`makhos/play/skill.py`:** how well the player is doing, for Rival.
- **`makhos/measure/styles.py`:** matches of the styles against Master, and the calibration of the win chance.

## Web server

- **`makhos/web/server.py`:** the routes. Only the files of `makhos/web/static/` present at the start are served, by exact name; no request is turned into a file path.
- **`makhos/web/games.py`:** games in memory, found by a random key in an HttpOnly cookie. Limits per server and per address.
- **`makhos/web/search.py`:** a second process that owns the engine and the networks. The compiled search holds Python's global lock, so in the web server
  itself it would stall everybody. Searches run in order of arrival, one waiting per game. If the process dies, the next search gets a new one.
- **`makhos/web/limits.py`:** limits the size and duration of a request and sets the security headers.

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

- **`makhos/neural/net.py`** (`MakhosNet`) and **`makhos/neural/resnet.py`** (`MakhosResNet`, sees the board as 8x8): 32 numbers in, 1024 policy logits and a value out.
  Load any checkpoint with `makhos/neural/loader.py`. They are far weaker than the engine; Explorer uses one to learn which moves are usual.
- **`makhos/neural/env.py`** and **`makhos/neural/mcts.py`:** environment and network-guided search (PUCT).
- **`makhos/neural/fast_search.py`, `makhos/neural/fast_selfplay.py`:** the same search for many games at once on the GPU. Not yet part of `makhos/neural/train.py`.
- **`makhos/learn/nnue.py`, `makhos/learn/tune_eval.py`:** learn the engine's evaluation from its own games ([guide](../model/training.md)).
- **`makhos/learn/backward.py`, `makhos/learn/midlate.py`, `makhos/learn/blind_spots.py`:** choose the positions from which those games start.
- **`makhos/neural/distill.py`:** teaches a network from the engine and the exact endgames.
- **`makhos/neural/curriculum.py`:** endgame samples and frequent middle-game positions as starting points.
- **`makhos/neural/train.py`, `makhos/neural/selfplay.py`:** the first version's self-play loop.
