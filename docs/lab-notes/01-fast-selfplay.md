# 01. Fast batched self-play

- **Question:** Can the graphics card play many training games at once?
- **Answer:** Yes, about 75 times as many games a minute (4,708 instead of 62).
- **Status:** done, belongs to the replaced first approach
- **Topic:** Network and training
- **Code:** `makhos/neural/fast_search.py`, `fast_selfplay.py`
- **Search:** MCTS, PUCT, self-play, GPU, การ์ดจอ

**Why:** self-play runs slow Python game code on the CPU, about 2.5 s per game per worker at 40 simulations, while the GPU is idle.

## Do
1. Batched PUCT search: many games in lockstep, tree and rules in numba, network calls batched on the GPU.
2. `search(evaluate, boards, sims, ...)` returning root visit counts and mean values (see shared interfaces). `evaluate(boards)` returns policy logits and values, so any network works.
3. Support root noise, temperature, the 50-ply and threefold draw rules in played games, and exact tablebase values at leaves.
4. `play_games(evaluate, starts, sims, ...)` returning states, policies and values in the format `train/train.py` stores.
5. Games stopped at the move limit must not be labelled as draws: drop the value target or mask it. Document the choice.

## Done when
- Moves and results match `engine/makhos.py` on random positions and full games.
- It picks the same clear best moves as `train/mcts.py` on test positions, and wins from tablebase-won positions at a comparable or better rate.
- Games per minute is measured against the old code with the same model and simulations.

## Log

**Status: done (2026-12-24).** 8 tests pass: `python -m pytest tests/test_fast_search.py`.

### Interface
```python
# train/fast_search.py
network_evaluator(model, device=None) -> evaluate          # any (B,32) -> (logits, value) network
search(evaluate, boards, sims, c_puct=1.5, noise=0.0, alpha=0.3, table=None,
       players=None, clocks=None, hist=None, rng=None) -> visits (B,1024) int32, values (B,1024) float32
# train/fast_selfplay.py
positions_from_envs(envs) -> boards, players, clocks, hist # to search a real game with its draw history
play_games(evaluate, starts, sims, batch=512, max_turns=200, table=None, stop_at_table=True, c_puct=1.5,
           noise=0.25, alpha=0.3, temperature=temperatures, unfinished='drop', rng=None, stats=None)
    -> states (N,32) int8, policies (N,1024) float32, values (N,) float32
```
`evaluate(boards)` takes int8 numpy boards and returns numpy arrays. `starts` is a game count (normal opening),
a list of `MakhosEnv`, or boards `(S, 32)`. `replay_buffer.extend(zip(states, policies, values))` fits `train.py`.

### Decisions
- **Games stopped at the move limit are dropped**, positions included. `unfinished='nan'` keeps them for the policy
  target with value NaN; the loss must then mask NaN. The default limit is 200 plies instead of 60.
- Same formula and visit counts as `train/mcts.py` (the first simulation expands the root, so visits sum to `sims - 1`).
  Same temperature schedule, noise, and policy targets (visits after temperature) as `train/selfplay.py`.
- A forced move is played without a search; its policy is one-hot, as the search would give.
- A simulation ending in a known result needs no network call, so a tree goes on until it needs one.
- A repeated source/target capture plays the same route as `MakhosEnv`, which is mirrored for player 2 (`players`).
- Preferring quicker tablebase wins with a per-ply value decay did not help (55% to 55-56%), so it was removed.
- All numba code is in `fast_search.py`, with a check that discards its cache when `tablebase.py` is newer.
  numba does not notice changes in functions imported from other files; stale code cost one debugging round here.
- numba 0.68.1 silently dropped writes to namedtuple fields made directly in a `prange` body.
  The parallel loops therefore only call serial functions.

### Results
All timings were taken while other agents' training and matches used the CPU and GPU, so they are noisy.
- Speed, `makhos_iter_170`, 40 simulations, 60-ply limit, tablebase, half book and half normal starts,
  3 workers (old) or 3 threads (new), run alternately in one script:

  | | games/min | plies/s |
  |---|---|---|
  | old, 36 games, two runs | 62, 65 | 35, 36 |
  | new, GPU, batch 512, 1,024 games, two runs | 4,708, 4,767 | 2,851, 3,000 |
  | new, GPU, batch 1024, 1,024 games | 6,176 | 3,839 |
  | new, network on CPU, batch 256, 256 games | 4,685 | 2,958 |

  About 75 times faster in games at batch 512, 80 times in plies. The network on CPU may use more than 3 threads.
- With heavier GPU load from another job, later runs gave 1,400-3,600 games/min (200 or 120-ply limits).
- Peak GPU memory reserved by PyTorch with `MakhosNet`: 24 MB (512 games).
- Rules: 150 random games match the engine on every ply (legal actions, board, clock, end, winner), covering wins,
  repetitions and the 50-ply rule, plus 40 or more shared source/target captures for both players.
- Search: same best move as `train/mcts.py` on 200 book positions at both 40 and 100 simulations.
  In the tests, visit counts are identical on at least 38 of 40 positions, with and without the tablebase.
- Winning 100 tablebase-won positions against the longest defence, 40 simulations, 200 plies: old 55%, new 55%.
- Move limit, 2,048 games: 1.8% unfinished at 200 plies, 3.4-4.8% at 120. About 12% of games reached 60 plies and
  did not end in a draw later; the old 60-ply limit labels all of these as draws.

### Known limits
- Search alone wins only 55% of won endgames, because all winning moves look equal. In real play, choose the move
  from the tablebase distance once it covers the position.
- The end of a run has few games left, so batches shrink and the GPU is used poorly. Use many more starts than `batch`.
- Not measured: speed with the new residual network (no checkpoint yet), and speed on an idle PC.
- The comparison scripts were temporary and are not in the project. Speed can be rechecked with
  `python -m train.fast_selfplay models/makhos_iter_170.pt --games 512`.

### Requests
- **`engine/makhos.py`, `make_move`: bug.** A king slide of two or more squares counts as a capture, so it resets the
  50-ply clock and the repetition history. King endgames can go on without a draw. The fast code copies this to match
  the engine. After fixing the engine, set `LONG_SLIDE_RESETS = False` in `train/fast_search.py` and run the tests.
- **`train/curriculum.py`** has the same numba cache risk: after changing `engine/tablebase.py` (such as 5 pieces),
  delete `train/__pycache__/curriculum.*.nbi`.
