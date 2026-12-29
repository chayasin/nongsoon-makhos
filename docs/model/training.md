# 2. Training the evaluation

The engine teaches itself: it plays games, and a small network learns to predict at a glance what a search finds out slowly.

```
        +--> games by the current engine --> positions with (search score, game result) --+
        |                                                                                 v
 new engine <-- wins two matches at equal time? <-- GPU: fit the network <-- all positions of all rounds
```

## 2.1 From hand-written values to a table: `makhos/learn/tune_eval.py`

The table evaluation is linear in 128 features, so finding the weights is logistic regression on game results (known in chess as *Texel tuning*):

```math
\min_w \; \mathrm{BCE}\big(\sigma(k \cdot x^\top w),\; y\big) + \lambda \lVert w - w_0 \rVert^2
\qquad y \in \{0, \tfrac12, 1\}
```

`w0` are the hand-written weights and `k` is the scale fitted first. It is solved with L-BFGS in seconds. 217,752 positions were enough to beat the hand-written values
**83.1% to 16.9%**. A second round brought nothing (51.0% +/- 3.5%): 128 numbers cannot say how pieces work together.

## 2.2 The network: `makhos/learn/nnue.py`

### Data

`python -m makhos.learn.nnue data` plays compiled games in several processes:

- **Start:** 2 to 10 random moves, or a board from a file (`--starts`, see 2.4).
- **Moves:** a search with a fixed number of nodes (2,000 in round 1, 10,000 since round 5). In 5% of cases a random move instead, so that unbalanced positions are seen too.
- **End:** as soon as the endgame table knows the result, so the final label is exact. Unfinished games after 200 plies are thrown away, not called draws.
- **Recorded:** quiet positions only (no capture available) with more than one legal move: board, search score, final result, game number.

Positions with captures are left out because the search never evaluates them either.

### Target

Two teachers with opposite weaknesses. The search score is precise but shares the engine's blind spots; the game result is the truth but very noisy.

```math
t = 0.7 \cdot \sigma(\text{search score} / 45) + 0.3 \cdot \text{result}
\qquad
\hat y = \sigma\big((\text{table} + 100 \cdot \text{net}) / 45\big)
\qquad
L = \mathrm{BCE}(\hat y, t)
```

The sigmoid turns scores into winning chances, so a mistake of 50 points matters near 0 and hardly at all at +800.

### Fit

| Setting | Value |
|---|---|
| Network | 128 -> 192 (clipped ReLU) -> 16 (ReLU) -> 1 |
| Start | Final neurons in pairs with opposite output weights: training begins with exactly the table evaluation and learns only a correction. Not all zero: [that was a trap](network-that-could-only-say-yes.md) |
| Optimiser | AdamW, weight decay 1e-4, one-cycle learning rate up to 4e-3 |
| Length | 30 epochs, batches of 8,192, all in GPU memory |
| Held out | Every 20th *game*. Splitting by position would leak: neighbouring positions of a game are nearly equal |
| Time | 75 s for 14.6 million positions on an RTX 3060 Ti |

Boards have at most 16 pieces, so a position is stored as 16 feature numbers and layer 1 is an `EmbeddingBag` (sum of rows). That is what makes it this fast.
Almost all the time goes into *playing the games* on the CPU, not into the GPU.

### Acceptance

A lower loss is not a reason to adopt a network. It must win a match **at equal time**: a slower network gets fewer nodes in proportion. As several candidates are tried,
a lucky one will win sometimes, so the winner has to repeat it in a **second match with new openings** ([experiments](experiments.md#how-we-measure)).

## 2.3 All rounds

| Round | New positions | What was new | Equal time, against the previous best | Second match | Result |
|---|---|---|---|---|---|
| 1 | 1.5 M | first network, 2,000 nodes per move | 63.7% +/- 3.1% | - | `net_v1` |
| 2 | 1.2 M | games by `net_v1` | 55.2% +/- 2.9% | - | `net_v2` |
| 3 | 0.8 M | 5,000 nodes | 55.7% +/- 2.8% | - | `net_v3` |
| 4 | 0.9 M | more of the same | 48.6% +/- 3.0% | - | rejected |
| 5a | - | 256 wide, same data | 47.1% +/- 2.8% (56.7% at equal nodes) | - | rejected: too slow |
| 5b | 0.5 M | 10,000 nodes | 54.3% +/- 2.8% | **49.8% +/- 2.1%** | rejected: did not repeat |
| 6 | 1.8 M | **chosen starting positions** (2.4), 5-piece table | 55.2% +/- 2.0% | 54.1% +/- 1.9% | `net_v4` |
| 7 | 8.0 M | much more of it, 192 wide | 53.9% +/- 1.6% | 55.3% +/- 1.7% | `net_v5` |
| 8 | 1.6 M | starts from blind spots (2.4) | 49.8% +/- 1.7% | 49.8% +/- 1.7% | rejected: no gain |
| 8, 512 wide | - | same data, faster engine | 54.3% +/- 1.6% | 54.3% +/- 1.7% | `net_v6` |
| 8, taught | - | labels from a big teacher network | 51.7% +/- 1.6% | 50.4% +/- 1.6% | rejected: too small a gain |
| 13 | - | 1,024 wide with 8 experts (small output networks: four by the number of pieces, each with and without a king), taught by two teachers, true results for 6 pieces | 54.5% +/- 1.5% | 55.5% +/- 1.5% | `net_v7` |
| 14 | - | the same without any test position in the data | 49.5% +/- 1.0% against 13 | - | as good; the honest one to compare with |
| 16 | - | **v7.1**: the design of `net_v7`, 79.5 million different boards, three times the training | 52.7% +/- 0.5% | 51.5% +/- 0.6% | not in this repository yet |
| v8 | - | new designs: three in a row, products, a third layer, shapes; against v7.1 | best so far 54.9% +/- 0.8% (random openings) | 52.3% +/- 0.7% (level openings) | in work ([64](../lab-notes/64-patterns-in-the-network.md), [68](../lab-notes/68-the-board-as-shapes.md)) |

512 wide and taught: [lab note 18](../lab-notes/18-bigger-network-and-teacher.md). Round 13 and 14: the matches of 27 December.

**Round 8 first scored 32%.** The data was fine: that network could only *raise* scores, a fault in how training started ([case study](network-that-could-only-say-yes.md)).
Two other starts on the same positions reached an error against the search of 0.126, that one 0.149.
The warning was in the training log before the match. Since then `fit` tries three starts, keeps the best on the held-out games, and warns if it is worse than the network in use.
Always compare the held-out error with the network you want to replace, *on the same positions*: adding data also changes the held-out set.

After round 5 the notes said "this network design seems to have reached its limit". That was wrong. Rounds 6 and 7 used the same design and improved it twice.
Several things changed at once in those rounds (where games start, the amount of data, the bigger endgame table), so we cannot say how much each contributed.

## 2.4 Choosing where games start

Ordinary self-play spends most of its time in positions the engine already understands. Three sources of better starting boards. In all of them only the *start* is chosen; scores and results
come from normal games, so the labels stay honest.

1. **Mid-late game (`makhos/learn/midlate.py`).** A 500,000-node search judged the moves of a 20,000-node search: with 8 to 10 pieces 7.5% of moves threw away more than 10% winning chance,
   against 1.7% with 5 to 7 pieces, where the endgame table helps. So games start from boards with 8 to 14 pieces.
2. **Backward from sacrifices (`makhos/learn/backward.py`).** Find positions in which a sacrifice is the best move, then take back 2 to 6 plies. The games show how such positions *arise*,
   and also what happens if the opponent does not walk into it. Details in the [sacrifice guide](sacrifices.md#36-chains-forward-and-backward).
3. **Blind spots (`makhos/learn/blind_spots.py`).** Positions with level material that the search called level (within 60 points), and that were then lost. This is *hard example mining*:
   129,861 starts, plus 6,834 kept apart as a test. It came from [a lost game](../lab-notes/16-kinging-races.md). **It did not help** (round 8):
   49.8% from openings and 49.9% +/- 0.9% on the 6,834 test positions. Two likely reasons, not tested: 70% of the training target is a search score by the same engine that has
   the blind spot, and the new positions were only 10% of the data. A deeper search as the teacher is the next thing to try.

A selection effect to keep in mind for the third: some of those games were lost only because of the 5% random moves, not because the position was bad.

## 2.5 Do it yourself

`data/` is not in the repository, so the first round starts from nothing. Games of people are not in it either. For `net_v7` the project used some of them: from round 10 on, many games of the engine against itself began at positions that people had reached. The moves and scores are the engine's own. Those positions stay private. All commands use the CPU except `fit`.

```bash
python -m makhos.engine.tablebase                                             # once, 216 MB, 10 minutes with 4 threads
python -m makhos.learn.nnue data --minutes 10 --nodes 2000 --workers 6        # games by the table evaluation alone
python -m makhos.learn.nnue fit --hidden 128                                  # writes data/nnue_net.npz
python -m makhos.learn.nnue match --pairs 400 --workers 6                     # against the table alone

python -m makhos.learn.nnue data --minutes 60 --nodes 10000 --workers 6 --use-net makhos/engine/weights/net_v6.npz
python -m makhos.learn.backward --minutes 15 --workers 6 && python -m makhos.learn.midlate
python -m makhos.learn.nnue data --minutes 60 --nodes 10000 --workers 6 --use-net makhos/engine/weights/net_v6.npz --starts data/midlate_starts.npz
python -m makhos.learn.nnue fit --hidden 192
python -m makhos.learn.nnue match --against makhos/engine/weights/net_v6.npz --pairs 800 --nodes 10000 --workers 6     # run it twice
```

With a graphics card, a big network can write the labels first: `python -m makhos.learn.teacher --minutes 90 --out data/teacher.pt`, then `fit --hidden 512 --teacher data/teacher.pt`.
`fit` and the teacher also use the graphics card of a Mac if PyTorch finds one (written, not yet tried on a Mac).

`fit` tries three random starts (`--tries`) and always uses every file in `data/nnue/`. To adopt a network, copy it to `makhos/engine/weights/` and change `BEST_NET` in `makhos/engine/alphabeta.py`, then run the tests.

### The fast way, in use now

The steps are the same. The games come from the Rust engine, 2.7 times as many as on 26 December ([lab note 56](../lab-notes/56-the-same-moves-faster.md)).

```bash
python -m makhos.learn.build --training                                       # the engine for this processor, a few minutes; needs Rust
python -m makhos.engine.small_table 2                                         # its small endgame table
python -m makhos.learn.fast data --native --minutes 60 --nodes 5000 --workers 10 --use-net NET.npz --starts STARTS.npz
python -m makhos.learn.nnue fit --hidden 1024 --experts 8 --out data/next.npz
python -m makhos.learn.fast match --native --net data/next.npz --against NET.npz --pairs 4000 --nodes 40000      # run it twice, with new openings
```

- **Proof:** more than 50% with the whole margin, in **both** matches. Networks of different width need `--equal-time`, or the slower one gets time for free.
- Use new starts. Games from the same ones repeat themselves: the share of new positions fell from 78% to 35% in one night.
- **Known fault:** `trimmed` in `makhos/learn/fast.py` cuts large weights when a network is written for the Rust engine. Measure the file that the engine reads, not only the training ([lab note 58](../lab-notes/58-the-network-that-was-cut.md)).

## 2.6 The first approach: AlphaZero-style networks

The project began with a policy and value network trained by self-play with Monte Carlo tree search (`makhos/neural/train.py`; the networks kept: [`models/README.md`](../../models/README.md)). After 171 iterations it scored
**1.2% +/- 2.4%** from openings against the alpha-beta engine at similar time per move. Likely reasons: far too few games for one PC, a flat network that does not see the board's
geometry, and a game of forced sequences, in which a fast exact search is hard to beat. The networks still have a use: Explorer asks one which moves are *usual*, in order to avoid them.

## 2.7 Ideas that are open

- Deeper scores for boards that are already there.
- Learning also who gets a king soon and how many pieces are left.
- A blend of the two teachers that changes with the number of pieces.

Tried since this page was first written: features for tempo explain almost nothing new ([67](../lab-notes/67-another-description-of-a-position.md)), and a fixed blend of 0.5 or 0.85 instead of 0.7 made no difference.
