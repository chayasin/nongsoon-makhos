# 06. Deep-search engine as the new base

- **Question:** Is a deep search with a simple evaluation better than the networks?
- **Answer:** Yes, by far: the best network scored 1 to 16% against it. It is the base of everything since.
- **Status:** in use
- **Topic:** Engine
- **Code:** `makhos/engine/alphabeta.py`
- **Search:** alpha-beta, null window, late move reductions, MCTS, ค้นลึก

## Finding
An independent alpha-beta engine with a simple hand-written evaluation beats the best network heavily.
`iter_171` with MCTS at 40 simulations (80 games per row, half openings, half middle games; files in `results/`):

| Alpha-beta setting | Network score, openings | Network score, middle game | Time per move, network / alpha-beta |
|---|---|---|---|
| 2,000 nodes | 8.8% +/- 6.4% | 16.2% +/- 8.9% | 82 ms / 3 ms |
| 50,000 nodes | 2.5% +/- 3.4% | 12.5% +/- 9.1% | 76 ms / 46 ms |

The 400-simulation result is in the log below.

## Decisions
- Alpha-beta is the base for playing and for styles, through `AlphaBeta.analyse()`, which scores every legal move.
- Networks are now useful for player mimicry and as a possible evaluation function, not as the main engine.
- `scripts/benchmark.py` is the outside yardstick for every network.

## Next
1. Learn the evaluation from alpha-beta games, and keep it only if it wins matches at equal time.
2. Offer networks alpha-beta games as training data instead of their own weak games.

## Log
- Round 1 of the learned evaluation: 5,239 games at 2,000 nodes, 217,752 quiet positions, 128 weights.
  Held-out loss 0.4763 -> 0.4261. Match against the hand-written evaluation at 2,000 nodes: 481 wins, 35 draws, 84 losses,
  83.1% +/- 2.9%. Adopted as `engine/eval_v1.npy` (`results/eval_round1.txt`).
- The benchmarks above used the hand-written evaluation and the old king-slide rule; rerun them with the final engine.

- `iter_171` with MCTS at 400 simulations against 50,000 nodes (40 games, started before the king-slide fix; `results/bench_171_s400_n50k.txt`):
```
makhos_iter_171.pt @400 sims vs alpha-beta @50000 nodes (mean depth 9.4)
  opening: network +0 =3 -17 | score 7.5% ± 7.5%
  middle game: network +3 =3 -14 | score 22.5% ± 13.6%
  time per move: network 1062 ms, alpha-beta 45 ms
```

- Round 2: 5,852 games from the `eval_v1` engine, 233,335 positions. Match against `eval_v1` at 2,000 nodes: 261 wins,
  90 draws, 249 losses, 51.0% +/- 3.5%. No measurable gain, so **not adopted** (`results/eval_round2.txt`).
  The 128-number piece-square table appears to have reached its limit. Next: a small network evaluation trained on the
  GPU, judged at equal time. It starts after task 2 frees the CPU, and can reuse the labels in `data/ab_labels`.
- Selective search (null windows, later quiet moves reduced): against the previous search at equal time, 10 ms per move, 1,812 games:
  860 wins, 369 draws, 583 losses, **57.6% +/- 1.9%**, mean depth 6.7 against 5.1 (`results/search_v2.txt`). Not adopted yet: four style tests fail with it; kept as `engine/alphabeta_dev.py`.
  Tool: `scripts/match_search.py`.
- Four style tests failed with it. In the failing position both searches see a lost game at higher depth and switch between near-equal
  moves, so the failures do not prove a missed combination. Added a safeguard anyway: moves that offer a capture are never reduced.
  With it all 22 style tests pass. New match running (`results/search_v2_protected.txt`).
- Selective search with the safeguard, 20 ms per move, 1,246 games: 491 wins, 296 draws, 459 losses, 51.3% +/- 2.1%. Not a measurable gain.
  The earlier 57.6% was at 10 ms and without the safeguard, so either could explain the difference. Next: without it at 20 ms (`engine/alphabeta_dev2.py`).
- Without the safeguard at 20 ms, 1,352 games: 608 wins, 319 draws, 425 losses, **56.8% +/- 2.0%** (`results/search_v2_unprotected_20ms.txt`).
  So the gain holds at this time and the safeguard is what costs it. Next: 100 ms per move, closer to real play, before adopting it.
- Same search at 100 ms per move, 618 games: 291 wins, 174 draws, 153 losses, **61.2% +/- 2.7%**, mean depth 10.3 against 7.6 (`results/search_v2_100ms.txt`).
  Adopted for the next engine: `engine/alphabeta_next.py` = this search + `net_v3`. It replaces `engine/alphabeta.py` after the current test series.
- `engine/alphabeta_next.py` (selective search + `net_v3`) against the current engine at 100 ms per move: see `results/next_vs_live_100ms.txt`.
- Fault seen in a live game: the search stopped at the first forced win it found, not the quickest. With a win in 9 plies available it
  gave a man away for one in 39, which is close to the 50-ply draw limit. `engine/alphabeta_next.py` now goes on until no quicker win can be
  left at that depth (`tests/test_quick_wins.py`): 9 instead of 39 plies, 17 instead of 43. The engine in the running series still has the fault.
