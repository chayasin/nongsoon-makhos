# Lab notes

What we tried, in the order we tried it: the idea, the command, the measured result and the decision, including failures. Written while working, so expect loose ends.
For an explanation of how things work, read the [study guide](../README.md) instead. Raw outputs of matches and training runs are in [results/](results/).

| Note | Question | Outcome |
|---|---|---|
| [00](00-focused-training.md) | Exact endgames and a middle-game book for the first networks | 10 iterations trained; later replaced by the search engine |
| [01](01-fast-selfplay.md) | Self-play for many games at once on the GPU | about 75 times faster |
| [02](02-network.md) | A network that sees the board as 8x8 | built and trained; still far weaker than the engine |
| [03](03-styles.md) | First play styles | worked, but too similar to each other |
| [04](04-integration.md) | Joining 1 and 2 | not finished: the search engine made it unnecessary |
| [05](05-player-mimicry.md) | Imitating real players | waiting for game files |
| [06](06-deep-search.md) | Alpha-beta search instead of networks | **the base of everything since** |
| [08](08-network-evaluation.md) | A small network inside the search, rounds 1 to 5 | `net_v1` to `net_v3` |
| [10](10-fun-styles.md) | Livelier styles: steering, unusual moves, เซ่น | the styles of today |
| [11](11-release-and-web.md) | Web app for several people | done, not online yet |
| [12](12-umbrella-sacrifice.md) | ทิ้งร่ม, shots, grand finales, puzzles | in Trickster and Risky |
| [13](13-mid-late-game.md) | 5-piece table, backward starts, rounds 6 and 7 | `net_v4` and `net_v5` |
| [14](14-sacrifice-chains.md) | Chains of up to 7 sacrifices, forward and backward | 1,051 chains |
| [15](15-tempting-to-beat.md) | Rival, and measuring how much chance a player gets | Rival gives about even games |
| [16](16-kinging-races.md) | Why a level position was lost | think longer when slipping; round 8 brought no gain |
| [17](17-output-signs.md) | Why some fits fail, and are wider networks better? | fixed how training starts; 512 wide wins per position (55.7%), draws at equal time (49.9%) |
| [18](18-bigger-network-and-teacher.md) | Can a wider network be fast enough, and can a big one teach it? | `net_v6` (512 wide): 54.3% twice at equal time |
| [19](19-small-endgame-table.md) | How small can the exact endgame table be? | 18 MB instead of 216 MB, nothing lost |
| [20](20-cool-search.md) | Can Trickster search for beauty instead of the win? | 35% more beauty per game, no fewer wins |

Missing numbers are parts that are not public.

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
