# Project plan: a strong Makhos AI with fun play styles

**Goal:** people enjoy playing against it. It must be strong first; styles and player mimicry are built on top.
One strong base model, several personalities. Styles choose among moves the base model considers sound.

These are working notes. To learn how the project works, start with the [study guide](../README.md).

## Old paths in these notes

The project was restructured on 2026-12-25. Notes written before that name the old places:

| Then | Now |
|---|---|
| `engine/makhos.py`, other `engine/` | `makhos/engine/rules.py`, `makhos/engine/` (weights in `weights/`) |
| `play/` | `makhos/play/` |
| `play/match.py`, `scripts/match_*.py`, `scripts/benchmark.py`, `scripts/evaluate.py` | `makhos/measure/` `styles.py`, `fun.py`, `people.py`, `search.py`, `styles_versions.py`, `benchmark.py`, `networks.py` |
| `train/nnue.py`, `tune_eval.py`, `backward.py`, `midlate.py`, `blind_spots.py`, `umbrella.py` | `makhos/learn/` |
| the rest of `train/`, `rl_env/makhos_env.py`, `models/*.py` | `makhos/neural/` (`env.py` is the environment) |
| `api/main.py`, other `api/`, `webapp/` | `makhos/web/server.py`, `makhos/web/`, `makhos/web/static/` |
| `phases/`, `docs/debug_history.md`, `docs/pipeline_flow.md` | `docs/history/` |

`python scripts/X.py` and `python -m train.X` became `python -m makhos.<folder>.X`.

## Status

| # | Task | File | Owner | Status | Depends on |
|---|---|---|---|---|---|
| 0 | Exact endgames + middle-game book, 10 training iterations | [00](00-focused-training.md) | main | done | - |
| 1 | Fast batched self-play on the GPU, about 75x faster | [01](01-fast-selfplay.md) | agent A | done | - |
| 2 | Board-aware network, taught by the deep-search engine | [02](02-network.md) | agent B | done | - |
| 3 | Play styles in the API and web app | [03](03-styles.md) | agent C | first version done; styles need to differ more | - |
| 4 | Join 1 + 2, gate new models, train the new base | [04](04-integration.md) | main | waiting | 1, 2 |
| 6 | Deep-search engine as the new base | [06](06-deep-search.md) | main | done | - |
| 8 | Network evaluation inside the deep search | [08](08-network-evaluation.md) | main | done; continued in 13 and 16 (`net_v5` is the default) | - |
| 10 | More fun, same strength | [10](10-fun-styles.md) | agent E | in progress | 3, 9 |
| 11 | v0.2 documents, web app for several people | [11](11-release-and-web.md) | agent F | done | 3 |
| 12 | ทิ้งร่ม for Trickster | [12](12-umbrella-sacrifice.md) | main | done | 10 |
| 13 | Mid-late game | [13](13-mid-late-game.md) | main | done: `net_v5` | 4, 8 |
| 14 | Sacrifice chains, for fun | [14](14-sacrifice-chains.md) | main | done | 13 |
| 15 | Tempting to beat | [15](15-tempting-to-beat.md) | main | in progress | 10 |
| 16 | Losing level positions | [16](16-kinging-races.md) | main | round 8 training | 13 |
| 5 | Mimic real players | [05](05-player-mimicry.md) | - | blocked: game files missing | 4, data |

## Rules for everyone working here

- Edit only the files your task owns. If you need a change elsewhere, write it under "Requests" in your task file.
- Keep your task file current: decisions, measured results with the command used, problems, what is left.
  Record failures and unmeasured things as such. Task notes belong here, not in temporary folders.
- Never overwrite or delete existing files in `models/` or `data/`. Do not commit or push to git.
- `makhos/engine/rules.py` is the reference for the rules. Check any faster code against it.
- Run Python as `venv/Scripts/python.exe` from the project root with `PYTHONUTF8=1`.
- The PC is shared (12 CPU threads, 8 GB GPU): use at most 3 worker processes/threads and 2 GB of GPU memory.
- Keep each check to about a minute, and run independent checks at the same time.
- Do not use recursive numba functions with `cache=True`: they crash when loaded from the cache.
- Do not connect to HosBase or any other game site. HosBase has no public API or bot permission.

## Shared interfaces

- Board: 32-vector int8 from the side to move, as in `MakhosEnv._get_perspective_board()` (`makhos/neural/env.py`).
- Action: `source * 32 + target` in that same view, 0..1023.
- Network: `(B, 32)` in, `(policy logits (B, 1024), value (B, 1))` out; value is for the side to move.
- Loading any checkpoint: `makhos/neural/loader.py: load_model(path, device='cpu')` (task 2 creates it).
- Search result: visit counts `(B, 1024)` and mean values `(B, 1024)` for the side to move at the root.
- Rules in numba, on 32-vectors: `makhos/engine/tablebase.py` (`generate`, `probe`, `load`).
