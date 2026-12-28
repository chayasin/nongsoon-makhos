# Workflow

Run everything from the project folder. The examples use `python` for the one in `venv/`
(`venv/Scripts/python.exe` on Windows, `venv/bin/python` elsewhere). On Windows set `PYTHONUTF8=1`.

## 1. Setup

```bash
python -m venv venv
venv/Scripts/pip install -r requirements.txt
python -m makhos.engine.tablebase
```

The last command builds `data/tablebase_5.npy` (216 MB; about 10 minutes with 4 threads, about an hour with one; it takes up to 8 threads by itself; `NUMBA_NUM_THREADS=2` makes it take fewer). The engine and the play styles need it.
All code is in the package `makhos/`; [architecture](architecture.md) shows the folders.

## 2. The local web page

```bash
python -m uvicorn makhos.web.server:app --port 8000
```

Open <http://127.0.0.1:8000>. Notes:

- Start **one** server process (no `--workers`): games are kept in its memory. A restart ends all games.
- It starts a second process for the search and compiles the engine, so the first answer takes about 20 s.
- `--reload` restarts it after each change to the code. A new file in `makhos/web/static/` also needs a restart.
- Without `--host` only this computer can reach it.

Trying the API by hand needs a cookie file, because each visitor has their own game:

```bash
curl -c game.txt -b game.txt -X POST localhost:8000/reset
curl -c game.txt -b game.txt -H "Content-Type: application/json" -d '{"style": "trickster", "nodes": 50000}' localhost:8000/ai-move
```

## 3. Tests

```bash
python -m pytest tests/test_web.py          # the server, about 35 s
python -m pytest tests/test_styles.py       # play styles and the engine
python -m pytest tests/                     # everything, 30 to 60 minutes
```

The server tests also need the package `httpx`.

## 4. Measuring

Never replace an engine, evaluation or network without a match that it wins. Give the result with its margin.

| Question | Command |
|---|---|
| Network against the engine | `python -m makhos.measure.benchmark models/NAME.pt --sims 40 --nodes 2000 --pairs 40` |
| Two networks | `python -m makhos.measure.networks OLD.pt NEW.pt --pairs 50` |
| Two versions of the search, equal time | `python -m makhos.measure.search engine.NEW makhos.engine.alphabeta --ms 20 --seconds 60` |
| Styles against Master | `python -m makhos.measure.styles --pairs 40 --nodes 50000` |

After an evaluation change, run `python -m makhos.measure.styles --calibrate` and update `SCORE_SCALE` in `makhos/play/styles.py`.

## 5. Training

| What | Command |
|---|---|
| Evaluation network of the engine | `python -m makhos.learn.nnue data`, then `fit`, then `match`; all steps in the [training guide](../model/training.md#25-do-it-yourself) |
| Starting positions for its games | `python -m makhos.learn.backward`, `python -m makhos.learn.midlate`, `python -m makhos.learn.blind_spots` |
| Sacrifice chains and puzzles | `python -m makhos.play.chains forward`, `python -m makhos.play.chains backward`, `python -m makhos.play.make_puzzles` |
| Piece values of the engine | `python -m makhos.learn.tune_eval games`, then `fit`, then `match` |
| Board-aware policy network, taught by the engine | `python -m makhos.neural.distill --label --minutes 14`, then `python -m makhos.neural.distill --samples 30000000 --out models/NEW.pt --control-out models/NEW_control.pt` (the default names overwrite `makhos_res_1`) |
| First version's self-play loop | `python -m makhos.neural.run_1000_games` |

The GPU is used if there is one. The engine itself plays on the CPU.

## 6. The fast engine

```bash
cd engine && cargo build --release --features native --bin makhos --target-dir target/native     # for this PC; again after every change of src/
python -m makhos.learn.build --training      # a faster one for training games on this PC only
engine/build.sh                              # for the browser, into engine/web/
```

Needs Rust (rustup.rs). Checks against Python: `python engine/check.py`, `style_check.py`, `cool_check.py`, `finders_check.py`, `table_check.py`.

## 7. Documents

`python docs/make.py` writes the [index of the lab notes](../lab-notes/README.md) and the [code map](code-map.md); `tests/test_docs.py` fails when they are old, when a link is dead, or when a note lacks its first lines.
A new lab note: take a free number and copy the six lines at the top of another one.
