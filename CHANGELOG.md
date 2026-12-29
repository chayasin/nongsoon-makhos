# Changelog

Numbers are measured; the commands and conditions are in `docs/lab-notes/`. "Score" counts a draw as half a win.

## v0.2 (not released yet)

On 28 December 2026 the history of this repository was started anew, to make it small and to remove networks made from real players' games.

### Stronger
- **New engine:** a deep alpha-beta search (`makhos/engine/alphabeta.py`) replaces the neural network as the main player. With 50,000 nodes
  (63 ms per move), `iter_171` (40 simulations, 83 ms) scored only 1.2% from openings and 10.0% from middle games against it.
- **Exact endgames:** a table with the result of all 145 million positions with 2 to 5 pieces (`makhos/engine/tablebase.py`).
- **Learned evaluation:** piece values per square (83.1% +/- 2.9% against the hand-written values at 2,000 nodes), then a small network on top.
  At equal time that network scored 63.7% +/- 3.1% against the values alone, and its second version 55.2% +/- 2.9% against the first.
- **`net_v6`, a network 512 wide** instead of 192: 54.3% against `net_v5` at equal time, in both of two matches (3,204 games). It became possible because
  scoring a position is 29% (192 wide) to 59% (512 wide) faster, with identical scores.
- **`net_v7`, 1,024 wide**, with eight sets of weights by the number of pieces: 54.5% and 55.5% (± 1.5) against `net_v6` at equal time. It runs in the Rust engine.
- **The engine in Rust** (`engine/`), as a program and as WebAssembly for the browser, checked against the Python version position by position.
- **All endings with 6 pieces** (`makhos/engine/tablebase6.py`): 2.4 billion positions, 2.6 GB, or 17.7 MB that say who wins.
- **The engine can remember its thinking between moves** (`choose(..., keep=True)`): 53.9% and 53.0% in two matches, and 8% less time per move.
- **A small endgame table** (`makhos/engine/small_table.py`): every exact 5-piece result and distance in 18 MB instead of 216 MB, for the coming browser version.

### More fun
- **Six play styles:** Master, Trickster, Explorer, Annoying, Risky and Rival (adapts to how well you play), with a separate difficulty setting.
- **Cool search:** Trickster looks three of its turns ahead for the most *beautiful* trick a person is likely to walk into: 35% more beauty per game against
  human-like players, no fewer wins, and faster moves.
- Trickster and Risky look for forced series of sacrifices and start the longest one that wins.
- **หมากกล:** a page with 32 sacrifice puzzles, with hints and solutions.
- **Chance:** when several tricks are good, he picks by how beautiful they are, and shows new ones before old ones (`makhos/play/shown.py`).
- Openings vary, so a lost game cannot simply be replayed.
- The web page says when the AI makes a sacrifice or an unusual move.

### Fixed
- **Training could produce a network that only raises scores**, depending on the random start (4 of 10 starts). The repaired start worked in 6 of 6 runs. How it was found: [case study](docs/model/network-that-could-only-say-yes.md).

### Easier to study
- **New structure:** one package, `makhos/`, with a folder each for the engine, play styles, training, measuring and the web app. The first approach is kept apart in `makhos/neural/`.
- **[Study guide](docs/study-guide.md)**: eight steps from the first idea to today, with questions and answers. The [pages behind it](docs/README.md) have the engine, training, sacrifices, styles and all experiments in detail.
- **Notes on the next network** ([64](docs/lab-notes/64-patterns-in-the-network.md) to [69](docs/lab-notes/69-races.md)): what it sees, how fast it is, what papers say, the board as shapes. Its code is not here yet.

### Web app
- **Several people can play at once.** Before, all visitors shared one board.
- The page and the API are served from one address. The separate web server on port 1010 is no longer needed.
- The page fits a phone, marks the last move and says that the opponent is an AI, in English and Thai.
- It recovers by itself when the server is briefly away. Games are lost if the server restarts.
- Searches run in their own process, one at a time in order of arrival, so they no longer hold up other visitors.
- Limits on games, idle time, request size, waiting searches and nodes. Only the files of the web page can be fetched.
- The page loads nothing from other sites (the Google font is gone).

### Training
- Batched self-play on the GPU, about 75 times faster in games per minute.
- A board-aware network (`makhos/neural/resnet.py`). Taught by the deep search, it scored 72.0% +/- 8.4% from openings against the
  old network trained on the same samples (40 simulations). It is still far weaker than the deep search.
- Tools to compare networks, engines and styles.

### Fixed
- A long king slide counted as a capture, which reset the draw counters. Networks up to `iter_172` were trained with this fault.
- "New Game" while the AI was thinking could make the AI move for the player.
- Moves were still accepted after a draw.

### Changed for users of the API
- **A game now belongs to a cookie.** Call `/state` or `/reset` first and send the cookie back; without it `/move` and `/ai-move` answer 404.
- Other web sites can no longer call the API from a browser (no CORS headers). `/docs` and `/openapi.json` are off.
- `nodes` is limited to 500,000 and `num_simulations` to 400. `model_name` must be a name from `/models`.
- `/state`, `/move` and `/ai-move` answers have a new field `last_move`. `legal_moves` is empty when the game is over.

### Known limits
- No reliable rating against people, and the difficulty levels are untested on people.
- The search does not know the 50-move draw rule and treats the first repetition as a draw.

## v0.1 (2026-04-25)

First public version: game rules, AlphaZero-style training, imitation of human players and a web page for one player.
