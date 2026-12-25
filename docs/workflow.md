# Workflow

Run everything from the project folder. The examples use `python` for the one in `venv/`
(`venv/Scripts/python.exe` on Windows, `venv/bin/python` elsewhere). On Windows set `PYTHONUTF8=1`.

## 1. Setup

```bash
python -m venv venv
venv/Scripts/pip install -r requirements.txt
python -m makhos.engine.tablebase
```

The last command builds `data/tablebase_5.npy` (about 10 minutes, 216 MB). The engine and the play styles need it.
All code is in the package `makhos/`; [architecture](architecture.md) shows the folders.

## 2. Web app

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
python -m pytest tests/                     # everything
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
| Evaluation network of the engine | `python -m makhos.learn.nnue data`, then `fit`, then `match`; all steps in the [training guide](training.md#25-do-it-yourself) |
| Starting positions for its games | `python -m makhos.learn.backward`, `python -m makhos.learn.midlate`, `python -m makhos.learn.blind_spots` |
| Sacrifice chains and puzzles | `python -m makhos.play.chains forward`, `python -m makhos.play.chains backward`, `python -m makhos.play.make_puzzles` |
| Piece values of the engine | `python -m makhos.learn.tune_eval games`, then `fit`, then `match` |
| Board-aware policy network, taught by the engine | `python -m makhos.neural.distill --label --minutes 14`, then `python -m makhos.neural.distill --samples 30000000 --out models/NEW.pt --control-out models/NEW_control.pt` (the default names overwrite `makhos_res_1`) |
| First version's self-play loop | `python -m makhos.neural.run_1000_games` |
| Imitating players from `data/playok/` | `python -m makhos.neural.behavioral_cloning` |

The GPU is used if there is one. The engine itself plays on the CPU.

## 6. Putting the web app online

Nothing has been put online yet. This is what it takes.

**Needs**
- Memory: 786 MB measured on Windows (server 90 MB, search 696 MB) with the CUDA build of PyTorch. Take a machine with 2 GB.
  Linux with the smaller CPU build of PyTorch was not measured.
- One CPU core for the search and a little for the rest. No GPU. All visitors share one search at a time.
- An always-on process. Hosting for static pages or short functions does not work, because games and the compiled engine stay in memory.
- HTTPS, from the host or from a proxy or tunnel in front. The game cookie is then marked secure.
- Files: `makhos/` and `models/` with one `makhos_iter_*.pt`. Run `python -m makhos.engine.tablebase`
  there, since `data/` is not in git. **Never copy `.env`**; the web app does not use it.

**Options** (prices looked up on 2026-12-24, before tax; check them again)

| Option | Cost | Good for | Drawbacks |
|---|---|---|---|
| Your own PC with a Cloudflare quick tunnel: `cloudflared tunnel --url http://localhost:8000` | No account needed; no price found on its page | Showing it to friends today | Temporary address, no uptime promise, for testing only. The PC must stay on, and shares its CPU with training |
| Your own PC with a named Cloudflare tunnel | Needs an account and your own domain; cost not looked up | A small, lasting site | The PC must stay on |
| Small virtual server with 2 GB, such as DigitalOcean | $12 a month with 1 core, $18 with 2 | A public site | You keep Linux updated and set up HTTPS, for example with Caddy |
| Hetzner cloud server | From 5.49 euro a month; size at that price not confirmed | Same, cheaper | Same. Check size and price in Singapore, which is close to Thailand |
| Hugging Face Docker Space, 2 cores and 16 GB | Free hardware, but creating one needs a paid plan | Little upkeep | Sleeps when unused. Use its direct address: the page refuses to be shown inside another page |

Start with the quick tunnel to let a few people try it, then move to a 2 GB server.

**Before opening it to the public**
- Start with `python -m uvicorn makhos.web.server:app --host 127.0.0.1 --port 8000 --limit-concurrency 200` and put the proxy or tunnel on the same machine.
  The server then learns visitors' real addresses from `X-Forwarded-For`, which the per-address limits need.
- If the proxy is on another machine, add `--forwarded-allow-ips` with the proxy's address. Without it all visitors count as one address.
  Do not use `*`: visitors could then invent addresses and avoid the limits.
- Add a limit on requests per second in the proxy. The app limits games and searches, not plain requests.
- Run it as a user without other rights, in a folder without private files, and have it restarted if it stops.
- Python packages are pinned to 2024 versions of the web server parts; update them first.
- Visitors' addresses appear in the server's access log. Turn it off with `--no-access-log` if you do not need it.

**Limits per server** (in `makhos/web/games.py`, `makhos/web/search.py`, `makhos/web/limits.py` and `makhos/web/server.py`)

| Limit | Value |
|---|---|
| Games at once | 500, and 30 per address (then the address's oldest game is dropped) |
| Idle time | 2 hours |
| Searches running or waiting | 20, and 5 per address, 1 per game |
| Nodes / simulations per move | 500,000 / 400 |
| Request body | 4,096 bytes, within 10 seconds |

On the busy development PC, two games at once (500,000 and 50,000 nodes) had waits of up to 4.8 seconds per move, queueing included.
If many people play, lower `MAX_NODES` first.
