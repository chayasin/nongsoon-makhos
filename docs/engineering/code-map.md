# Code map

One line for each file, written by `python docs/make.py` from its first sentence. **(run)**: can be started by itself; `--help` lists the options.
Tests are in `tests/`, one file for each topic: `tests/test_styles.py` tests `makhos/play/styles.py`.

## `makhos/`: Where the files are kept

- `paths.py` Where things are kept.

## `makhos/engine/`: Strength: rules, exact endings, search, weights

Start: `python -m makhos.engine.NAME`

- `alphabeta.py` Deep alpha-beta search for Makhos, on the numba rules in makhos/engine/tablebase.py.
- `native.mjs` The native engine (engine/src/native.rs) for node: a process of its own that answers through pipes. const e = await native(program, net, table5, folder of the 6-piece files, the compact ...
- `rules.py` The rules of Makhos in plain Python, the reference for every faster version: MakhosState holds a game, get_legal_moves() lists the moves.
- `rust.mjs` The Rust engine as a process for makhos/engine/rust.py.
- `rust.py` The Rust engine in the place of AlphaBeta: the same search with integers, several times as fast.
- `small_table.py` (run) The endgame table made small enough for a browser: the same results from 5 to 18 MB instead of 216 MB.
- `tablebase.py` (run) Exact endgame tablebase for Makhos (every position with 2..MAX_PIECES pieces).
- `tablebase6.py` (run) Exact endgame tables one layer at a time: every position with 6 pieces, from the finished table of 2 to 5 pieces.

## `makhos/play/`: Fun: tricks, styles, opponents

Start: `python -m makhos.play.NAME`

- `board.py` Conversions between the reference engine (MakhosState) and the 32-vector rules in makhos/engine/tablebase.py.
- `book.py` The opening book of makhos/learn/book.py for Master.
- `card.py` The rules and the network on the graphics card, for millions of positions at once.
- `card_tricks.py` Finds positions with a trick on the graphics card, many thousands at once.
- `chains.py` (run) Chains of sacrifices: every offer has to be taken, until the win is proven (docs/lab-notes/14-sacrifice-chains.md).
- `cool.py` Cool search: not "which move wins?" but "which move leads to something beautiful?".
- `forced.py` (run) Real sacrifices and gifts.
- `groups.py` Building the groups of pieces that make a trick possible (makhos/learn/groups.py, lab note 44): a man goes where a trick stands at our next turn.
- `make_puzzles.py` (run) Make makhos/web/static/puzzles.json from the sacrifice chains found by makhos/play/chains.py.
- `point.py` What a quiet เซ่น is for.
- `sacrifice.py` Sacrifice detection.
- `sen.py` เซ่น: a sacrifice that takes nothing back.
- `shown.py` Chance between cool moves, and what one person has already been shown, so that the same one does not come again too soon.
- `signature.py` What a trick is, apart from the board it stands on, so that the same trick can be found again elsewhere.
- `skill.py` How well someone is playing, from their latest moves.
- `styles.py` Play styles: one strong engine, several personalities.
- `taste.py` Beauty as a number: pieces given + 1.5 x pieces taken at once + 2.5 if it also wins, and a little for a ร่ม.
- `trick_tree.py` A trick with everything the opponent may answer: every branch, our best answer to it and the score after each of our moves, so that a page can show them all and none of the lines shown ...
- `umbrella.py` (run) Tricks that start with an offer (docs/model/sacrifices.md).

## `makhos/learn/`: Training: games, positions, networks, books

Start: `python -m makhos.learn.NAME`

- `backward.py` (run) Backward from good sacrifices: boards from which a sound ทิ้งร่ม, shot or big sacrifice can be reached.
- `blind_spots.py` (run) Start positions the engine misjudged: level material, 8 to 14 pieces, a search score near zero, and yet the game was lost.
- `book.py` (run) Our own opening book, made only by our own search.
- `build.py` (run) Build the engine as a program with profile-guided optimisation: the compiler sees which ways training games really take.
- `card_search.py` (run) Looks for real tricks in millions of positions: the graphics card proposes (makhos/play/card_tricks.py), the engine decides (makhos/play/forced.py).
- `exact.py` What the 6-piece endgame table says about the positions of the training data.
- `fast.mjs` Plays engine games with the browser's Rust engine, for makhos/learn/fast.py.
- `fast.py` (run) Training games and matches with the Rust engine of the web app: the search of makhos/engine/alphabeta.py, about 3.5 times as fast.
- `groups.py` (run) Groups of pieces that make a trick possible, whatever stands on the other squares (the owner's idea, docs/lab-notes/44-groups-of-pieces.md).
- `midlate.py` (run) Start positions for training the mid-late game: boards from backward search plus as many ordinary self-play boards with 8 to 14 pieces.
- `nnue.py` (run) Train and test the small network used by makhos/engine/alphabeta.py.
- `teacher.py` (run) A big network as a teacher.
- `teacher_designs.py` (run) Which design makes the best teacher?
- `tune_eval.py` (run) Learn the alpha-beta evaluation table from the engine's own games.
- `two_teachers.py` How to mix the answers of two teachers (data/teacher.pt, data/teacher_long.pt), and where they disagree (data/disagree.npz).
- `umbrella.py` (run) Learn how likely a ทิ้งร่ม (makhos/play/umbrella.py) is soon, from self-play games.

## `makhos/measure/`: Matches and counts: is it really better?

Start: `python -m makhos.measure.NAME`

- `benchmark.py` (run) Measure a network with MCTS against the independent alpha-beta engine.
- `book_match.py` (run) What is the opening book worth?
- `fun.py` (run) How much of a chance does a style leave its opponent?
- `keep_cache.py` Master with the cache kept between moves against Master without.
- `networks.py` (run) Compare two checkpoints head to head, from openings and from middle-game boards.
- `real_tricks.py` (run) Real tricks and gifts per game (makhos/play/forced.py), how deep they are, and the score of Trickster against a plain opponent: Master with fewer nodes.
- `search.py` (run) Match two versions of the search module at equal time: the candidate against the current one.
- `sound_tricks.py` Are the tricks found by the cool search sound?
- `styles.py` (run) Measure each style against Master with the same engine and the same number of nodes.
- `styles_v1.py` The styles before task 10, kept only for comparisons (makhos/measure/styles_versions.py).
- `styles_versions.py` (run) Compare makhos/play/styles.py with the earlier makhos/measure/styles_v1.py: both play Master (from makhos/measure/styles_v1.py) from the same starting positions, alternating game by game so ...
- `supply.py` (run) Why does Trickster show few real sacrifices: are they not there, or does he not play them?
- `supply_where.py` (run) Where real, sound tricks come up (makhos/measure/supply.py): in which positions, and after which openings.

## `makhos/web/`: The page of the Python engine, for this PC

Start: `python -m uvicorn makhos.web.server:app --port 8000`

- `games.py` One game per visitor, kept in memory.
- `limits.py` ASGI wrapper for every request: small bodies only, no endless uploads, and safe response headers.
- `search.py` The AI's moves, computed one at a time in a separate process.
- `server.py` Web server for playing against the AI: the page and its API on one address, one game per visitor.

## `makhos/web/static/`: What that page loads

- `app.js` The local web page: board, moves and the choice of styles, on top of the API of makhos/web/server.py.
- `puzzles.js` The solutions are in puzzles.json, so everything here happens in the browser (makhos/play/make_puzzles.py)

## `engine/src/`: The Rust engine: as a program and in the browser

Start: `cargo build, see docs/engineering/workflow.md`

- `clock.rs` How long nothing has happened, for endings with 6 pieces: the game is drawn after 50 plies without a capture or a man's move.
- `compact.rs` Win, draw or loss of every position with 6 pieces, in a file a browser can load (made by compact_make.rs).
- `compact_make.rs` Makes the file of compact.rs from the 70 files of tablebase6.py, and compares every position with them. makhos --make-compact tablebase_5.npy table6 out.bin [endings to try, such as ...
- `cool.rs` The search for beauty: makhos/play/cool.py.
- `cores.rs` Several cores for one search, only as a program: makhos ... --threads=4.
- `files.rs` The exact endgame tables of the native engine: tablebase_5.npy (makhos/engine/tablebase.py) and the 70 files with every 6-piece position (makhos/engine/tablebase6.py).
- `finders.rs` Tricks that can be proven by playing out captures: makhos/play/sacrifice.py, umbrella.py and chains.py.
- `games.rs` Training games inside the program: `play` of makhos/learn/fast.mjs without node and without a pipe between them.
- `harvest.rs` What a search learned on its way: positions inside its tree, with the score it gave them.
- `lib.rs` The search of makhos/engine/alphabeta.py for the browser, with the network in integer maths.
- `memory.rs` The positions a search remembers: one entry of 16 bytes for each place, the newest position stays.
- `native.rs` The engine as a program for self-play and matches.
- `network.rs` The evaluation: a table of squares and a network in integer maths, as `evaluate` in makhos/engine/alphabeta.py.
- `prove.rs` Proof instead of judgement: does the side to move win a position against every defence?
- `style.rs` How Trickster (and Master) choose a move: `choose` of makhos/play/styles.py, with the same limits and order of thoughts.
- `table.rs` The small endgame table (makhos/engine/small_table.py, step 2) in the browser.

## `engine/`: Checks that Rust and Python play alike

Start: `python engine/NAME.py`

- `build.sh` Build the engine for the browser, with and without SIMD (older phones), into engine/web/.
- `check.mjs` Called by check.py: the same positions in every version of the browser engine
- `check.py` (run) Does the browser engine play exactly like the Python engine?
- `cool_check.mjs` Called by cool_check.py: the same calls in one build of the browser engine; prints the answers and the times
- `cool_check.py` (run) Is src/cool.rs the same as makhos/play/cool.py?
- `export_net.py` (run) Write the evaluation in use as integers for the browser
- `finders_check.mjs` Called by finders_check.py: run the finders of the WebAssembly engine on a list of boards. node finders_check.mjs engine.wasm job.json answer.json
- `finders_check.py` (run) Do the finders of the browser engine (src/finders.rs) answer exactly like the Python ones?
- `style_check.mjs` Called by style_check.py: the same choices in the browser engine
- `style_check.py` (run) Does Trickster in the browser decide exactly like Trickster in Python?
- `table_check.mjs` The endgame table in WebAssembly against the full Python table.
- `table_check.py` (run) Does the small endgame table in WebAssembly give the same numbers as the full Python table?

## `engine/web/`: The engine in a page

- `bench.js` Positions searched per second, for each version of the engine. node engine/web/bench.js
- `engine.js` A thin wrapper around the compiled engine.
- `js-engine.js` The same search in plain JavaScript, only to answer "is WebAssembly worth it?" (dev/bench.html, engine/check.py).
- `rules.js` The rules of Makhos, as in makhos/engine/rules.py.

## `makhos/neural/`: The first approach (networks with tree search), kept apart

Start: `python -m makhos.neural.NAME`

- `arena.py` (run) First approach: two networks play each other with MCTS
- `curriculum.py` Focused training data for the middle game and the endgame.
- `distill.py` (run) Teach the board-aware network from alpha-beta search (makhos/engine/alphabeta.py) and the exact endgame tablebase.
- `env.py` First approach: the game as a gymnasium environment, always seen by the side to move.
- `fast_search.py` Batched PUCT search for Makhos.
- `fast_selfplay.py` (run) Fast self-play: many games at once on top of makhos/neural/fast_search.py.
- `loader.py` Load and save any project network.
- `mcts.py` First approach: Monte Carlo tree search guided by a network (PUCT).
- `net.py` First approach: MakhosNet, 32 numbers in, 1,024 move scores and a value out.
- `pgn_parser.py` Reads game files (squares 1 to 32).
- `resnet.py` Board-aware residual network.
- `run_1000_games.py` (run) First approach: starts the training loop of makhos/neural/train.py.
- `run_focused.py` (run) Continue training with extra weight on the middle game and exact endgames.
- `selfplay.py` (run) First approach: one training game of a network against itself.
- `train.py` (run) First approach: the training loop, games against itself and then a fit.

## `docs/`: Documents

Start: `python docs/make.py`

- `make.py` (run) Writes the two index pages that nobody should write by hand
