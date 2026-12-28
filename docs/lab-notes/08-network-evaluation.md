# 08. Network evaluation inside the deep search

- **Question:** Does a small network inside the search pay for its time?
- **Answer:** Yes: 63.7% ± 3.1 at equal time in round 1. Rounds 1 to 5 gave `net_v1` to `net_v3`.
- **Status:** in use
- **Topic:** Network and training
- **Code:** `makhos/learn/nnue.py`, `makhos/engine/alphabeta.py`
- **Search:** NNUE, evaluation, rounds 1 to 5, ฝึกเครือข่าย

**Why:** the 128-number piece-square table stopped improving (task 6, round 2). It cannot see how pieces work together.

**Design:** score = `eval_v1` table + a small network (128 inputs: 4 piece kinds x 32 squares). Trained on the GPU, run in numba on the CPU.
Targets blend the engine's own search score with the game result.

**Adopt only if** it beats the current engine at equal thinking time, not just at equal nodes. Then it replaces `engine/alphabeta.py`;
styles must be recalibrated (`python -m play.match --calibrate`).

## Log
- Round 1: 41,757 games, 1,539,736 positions made by the `eval_v1` engine at 2,000 nodes (10 minutes, 7 workers). Training took 6 s on the GPU.
  Held-out outcome loss 0.5645 -> 0.4917. Match over 812 games: equal nodes 67.7% +/- 2.8%; **equal time 63.7% +/- 3.1%**
  (474 wins, 86 draws, 252 losses). Speed 639,000 against 807,000 nodes/s, a 21% cost. Saved as `engine/net_v1.npz`
  (`results/nnue_round1.txt`). Not yet switched on in `engine/alphabeta.py`.
- Round 2: positions made by the engine with `net_v1`, trained together with round 1, matched against `net_v1`.
- Round 2 result: 31,176 more games (2,692,043 positions in all), 10 s of GPU training. Against `net_v1` over 812 games:
  equal nodes 56.8% +/- 2.9%, equal time 55.2% +/- 2.9%. **Adopted** as `engine/net_v2.npz`, now the default in `engine/alphabeta.py`
  (the development copy `engine/alphabeta_nn.py` is gone).
- Final benchmark with the fixed king-slide rule, `iter_171` (40 simulations, 83 ms per move) against this engine (50,000 nodes, 63 ms):
  the network scored 1.2% +/- 2.4% from openings and 10.0% +/- 7.5% from middle games (`results/bench_171_vs_net_v2.txt`).
- Round 3 (running): positions from the `net_v2` engine at 5,000 nodes instead of 2,000, 20 minutes with 6 workers, matched against `net_v2`.
- Round 3 result: 20,631 games at 5,000 nodes (3,459,029 positions in all), 14 s of GPU training. Against `net_v2` over 804 games:
  equal nodes 55.0% +/- 2.7%, **equal time 55.7% +/- 2.8%** (371 wins, 153 draws, 280 losses). Saved as `engine/net_v3.npz`; to be made the
  default after the current Trickster test series, which must use one engine throughout.
- Round 4 (running): games by `net_v3` at 5,000 nodes, 30 minutes, 4 workers, matched against `net_v3`.
- Round 4: 23,746 more games (4,339,922 positions). Against `net_v3` over 800 games: equal nodes 50.9% +/- 2.8%, equal time 48.6% +/- 3.0%. **Not adopted.**
- Round 5 (running) changes the method: first 256 inputs to the hidden layer instead of 128 on the same positions, then games by the selective
  search (`engine/alphabeta_next.py`) at 10,000 nodes. Both are matched against `net_v3` with that search.
- Round 5, wider (256), same positions: equal nodes 56.7% +/- 2.8%, but 25% slower: equal time 47.1% +/- 2.8%. **Not adopted.** (`results/nnue_round5_wide.txt`)
- Round 5, 14,286 games by the selective search at 10,000 nodes (4,886,684 positions): equal nodes 52.6% +/- 2.8%, equal time 54.3% +/- 2.8% over
  800 games. Saved as `engine/net_v4.npz`. As this was the third candidate tried against `net_v3`, it has to win a second match with new positions
  and 5,000 nodes before it becomes the default (`results/nnue_round5_confirm.txt`).
- Confirming match, 1,200 games per line at 5,000 nodes: equal nodes 50.3% +/- 2.1%, equal time 49.8% +/- 2.1%. The first result did not repeat, so round 5 is
  **not adopted**; `net_v3` stays (the candidate is kept as `data/nnue_net_r5.npz`). Three attempts in a row brought nothing (round 4, wider, round 5):
  this network design seems to have reached its limit. Training stops here for v0.2.
- **Later:** the limit was not reached. Rounds 6 and 7 (task 13) chose better starting positions and used much more data, and were adopted as `net_v4` and `net_v5`.
