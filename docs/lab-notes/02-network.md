# 02. Board-aware network

- **Question:** Is a network that sees the board as 8x8 better?
- **Answer:** Better than the flat one, still far weaker than the engine.
- **Status:** replaced
- **Topic:** Network and training
- **Code:** `makhos/neural/resnet.py`, `distill.py`
- **Search:** residual network, convolution, distillation, iter_171

**Why:** `MakhosNet` treats the board as a flat list of 32 numbers. Endgame result accuracy stalls near 70%.

## Do
1. A small residual convolutional network on the 8x8 board with separate piece planes and the shared input/output format. It must stay fast enough for CPU play in the web app.
2. `load_model(path, device)` for both old raw state dicts and new checkpoints (`{'arch', 'config', 'state_dict'}`). Old files saved on a Mac need `map_location`.
3. `train/distill.py`: teach it from the latest `models/makhos_iter_*.pt` on varied boards, plus exact tablebase samples (`train/curriculum.py`). Generate boards; do not rely on the replay buffer, which training may be rewriting.
4. As a fair control, train the old architecture on the same data for the same number of samples.

## Done when
- Endgame accuracy (`curriculum.endgame_accuracy`) and agreement with the teacher on held-out boards are reported for both networks.
- Speed is measured on GPU batches and single CPU boards.
- The first checkpoint is saved as `models/makhos_res_0.pt`.

## Log

### Interfaces
- `models/resnet.py`: `MakhosResNet(channels=64, blocks=5, policy_dim=32, value_dim=64)`. Trained checkpoints use 6 blocks (474k parameters).
- `models/loader.py`: `load_model(path, device='cpu')`, `save_model(model, path)`, `build_model(arch, config=None)`,
  `to_checkpoint(model)`, `from_checkpoint(data, device='cpu')`. Architectures: `mlp`, `resnet`. Loaded models are in eval mode.
- The new network has batch normalisation: call `.eval()` before playing or searching, and `.train()` only while training.

### Run 0: old teacher (`iter_172`), 2026-12-24
`python train/distill.py --samples 36000000`, full settings and output in [02-distill-run.txt](results/02-distill-run.txt).
That version of the script was replaced by the alpha-beta one below, so this run cannot be repeated with the current file.

| | `makhos_res_0` | control (`makhos_res_0_control`) | `iter_172` |
|---|---|---|---|
| Endgame result accuracy (5 x 6,000 held out) | 93.6% | 86.5% | 69.4% |
| Endgame move accuracy | 96.7% | 92.4% | 83.7% |
| Same move as `iter_172`, 59,584 held-out boards | 69.4% | 66.4% | - |
| Value correlation with `iter_172` | 0.892 | 0.880 | - |

**The new network lost to the control in direct play without search:** 47.4% +/- 1.2% by policy alone and
44.2% +/- 1.1% with one-move lookahead (4,000 games each). It copies the weak teacher more closely, and that does not help it.
Both beat `iter_172` only through the exact endgames and smoother values. Do not use `makhos_res_0` as a base.

### Run 1: alpha-beta teacher
Teacher changed to `AlphaBeta.analyse` at the coordinator's request.
- Node count, measured on 150 book boards against 300,000 nodes (regret in hundredths of a man):
  1,000 nodes 1.2 ms, regret 28 | 2,000: 2.5 ms, 24 | 4,000: 4.6 ms, 13 | 8,000: 9.7 ms, 5.5 | 16,000: 20.8 ms, 5.8. Chose 5,000.
- Boards come from alpha-beta games (half from openings, half from the book) with varied temperature and 10% random moves.
- Policy target: softmax(score / 15), value target: tanh(score / 200), proven results +/-1. These scales are choices, not tuned.
- The score of each move also labels the position after it (value only). Batch: half boards, a quarter such positions, a quarter exact endgames.

Commands: `python train/distill.py --label --minutes 14` ([log](results/02-label-run.txt): 3 workers, 467,996 boards, mean depth 4.8, about 557 boards/s in total),
then `python train/distill.py --samples 30000000` ([log](results/02-distill-ab-run.txt): 452,269 distinct boards, 3.38M positions after a move, 2M endgames;
control 49 s, new network 552 s). Labels are in `data/ab_labels/`, made with the original hand-written evaluation, before `eval_v1`.

| | `makhos_res_1` | control (`makhos_res_1_control`) | `iter_172` |
|---|---|---|---|
| Endgame result accuracy (5 x 6,000 held out) | **92.8%** | 84.6% | 69.4% |
| Endgame move accuracy | **96.2%** | 92.3% | 83.7% |
| Picks a best alpha-beta move, 9,308 held-out boards | **63.1%** | 57.0% | 37.3% |
| Mean loss per move, hundredths of a man (capped) | **44** | 60 | 117 |
| Value error / correlation with alpha-beta | **0.097 / 0.967** | 0.134 / 0.944 | 0.379 / 0.709 |
| Against alpha-beta 2,000 nodes, MCTS 40 sims, openings | 9.4% +/- 5.7% | 5.0% +/- 4.4% | 1.2% +/- 2.4% |
| Same, middle game | 31.2% +/- 7.0% | 23.1% +/- 7.5% | 8.8% +/- 4.5% |
| Time per move in those games | 82 ms | 51 ms | 66 ms |
| GPU boards/s, batch 4,096, normal / half precision | 118k / 205k | 5.5M / 15M | same as control |
| CPU, one board, one thread | 0.95 ms | 0.05 ms | 0.05 ms |

`makhos_res_1` against the control:

| Setting | Score |
|---|---|
| Policy alone, no search (4,000 games) | 64.4% +/- 1.2% |
| One-move lookahead (4,000 games) | 67.6% +/- 1.1% |
| MCTS 40 sims, openings (100 games) | 72.0% +/- 8.4% |
| MCTS 40 sims, middle game (100 games) | 63.0% +/- 7.2% |

Against `iter_172`: 89.6% by policy alone, 90.2% with one-move lookahead (4,000 games each).

Benchmark command: `python scripts/benchmark.py MODEL --sims 40 --nodes 2000 --pairs 40 --workers 2`, outputs in `results/bench_*_s40_n2k.txt`.
All three ran against the same `engine/alphabeta.py` (with `eval_v1`), so they are not comparable with the earlier `iter_171` rows in task 6.
Search match: `python train/distill.py --search-match models/makhos_res_1.pt models/makhos_res_1_control.pt --pairs 50`.

### Conclusions
- With a good teacher the board-aware network is better than the control at equal samples and equal simulations.
- It is still far weaker than alpha-beta at 2,000 nodes, which also uses about 40 times less time per move. It is not a replacement for that engine.
- The teacher matters as much as the architecture: the same new architecture was no better than its control in direct play with the old teacher.

### Doubts and gaps
- The benchmark gap between the new network and the control is within the margins; the direct matches are what separate them.
- Equal samples favours the slower network on training time (552 s against 49 s). A control with equal training time was not tried.
  Nor was a match at equal thinking time; on one CPU thread the new network costs about 18 times more per board.
- One training seed only. Label depth is shallow (4.8). More labels, more nodes and `eval_v1` labels are untested.
- Held-out boards come from the same games as training boards, so they can be close relatives of them.

### Requests
- Task 4: `scripts/evaluate.py`, `train/selfplay.py` and `train/train.py` still build `MakhosNet` directly. Use `models/loader.py`
  (`to_checkpoint` / `from_checkpoint` for worker processes) before using a `makhos_res_*` file there. Checked by reading only.
- README status row for this task: done.
