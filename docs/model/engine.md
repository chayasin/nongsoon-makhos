# 1. The engine

Three parts: exact endgames, a search, and an evaluation. Everything runs on one CPU core, compiled with [numba](https://numba.pydata.org/).
At about 650,000 nodes per second it searches 13 to 16 plies deep in a middle game with 500,000 nodes.

## 1.1 Exact endgames: `makhos/engine/tablebase.py`

Every position with 2 to 5 pieces is solved once and stored as one byte.

### Indexing: a perfect hash

The table has no keys. The index is computed from the position: which squares are occupied, and what stands on them.

For occupied squares `s1 < s2 < ... < sn` (combinatorial number system) and piece codes `c` in 0..3:

```
rank  = C(s1,1) + C(s2,2) + ... + C(sn,n)        which of the C(32,n) sets of squares
code  = c1 c2 ... cn read as a base-4 number     own man, own king, their man, their king
index = OFFSET[n] + rank * 4^n + code
```

This is a bijection, so `decode()` can walk through all positions by counting. Sizes:

| Pieces | C(32,n) * 4^n |
|---|---|
| 2 | 7,936 |
| 3 | 317,440 |
| 4 | 9,205,760 |
| 5 | 206,209,024 |
| Total | 215,740,160 bytes |

About 145 million of these are legal; the rest (men on their promotion row, one side without pieces) are marked `127`.
Positions are stored only from the side to move, which halves the table.

### Solving: iteration by distance

Stored values: `0` draw, `k > 0` win in k plies, `-(k+1)` loss in k plies. Start with every position a draw, then for `k = 0, 1, 2, ...`:

```
odd k :  win in k   if SOME move leads to a position lost for the opponent within k - 1 plies
even k:  loss in k  if EVERY move leads to a position won for the opponent within k - 1 plies   (no moves at all: k = 0)
```

Whatever is still undecided when two passes in a row change nothing is a real draw. Captures lead into smaller tables, so 2 pieces are solved first, then 3, 4 and 5;
passes continue at least as long as the longest win of the smaller tables, since those results can still flow in.

Forward passes over all positions are simpler than the usual retrograde method with un-moves, and parallelise with one `prange`.
Two threads may read a value while it is being written, but a value written in pass `k` is never accepted in the same pass, so order does not matter.

Result: 563 s with 4 threads; 54.5% won, 8.8% drawn and 36.7% lost with 5 pieces; the longest win takes 99 plies.
**Check used:** for 1.4 million random positions the stored value must follow from the values of its children.

**Not covered:** the 50-ply and repetition rules. A 99-ply win may be a draw in a real game unless captures or man moves restart the count.

## 1.2 Search: `makhos/engine/alphabeta.py`

Negamax with alpha-beta, repeated for depth 1, 2, 3, ... until the node limit.

```
negamax(board, depth, alpha, beta):
    no own pieces                -> -WIN + ply
    at most 5 pieces             -> exact result from the table, adjusted by ply
    position already on the path -> 0
    generate moves; none         -> -WIN + ply
    depth <= 0 and no capture    -> evaluate(board)
    transposition table hit deep enough -> use it
    for each move, best guess first:
        first move : full window
        later moves: null window, quiet ones at reduced depth; repeat in full if better than expected
```

| Technique | Detail |
|---|---|
| Move order | Move from the transposition table first, then the *history* score: `history[action] += depth^2 + 1` whenever a move caused a cutoff |
| Forced replies | A position with a single legal move costs no depth. Makhos has many, so sacrifices are seen much deeper than the nominal depth |
| Captures | Never evaluated in the middle of an exchange: with a capture on the board the search goes on, even at depth 0. Captures are compulsory, so there is no "stand pat" option as in chess |
| Late move reductions | From the third move, at `depth >= 3`: reduce by `1 + (move number >= 6) + (depth >= 7)`. Never for a man about to promote |
| Transposition table | 2^20 entries: score, depth, bound type, best move. Win distances are stored relative to the node, not the root |
| Repetition | The first repetition counts as a draw, which finds the same results sooner |
| Quickest win | With a win in `n` found, deepening continues until depth `n`, so no quicker one is missed |

The reductions are worth **61.2% +/- 2.7%** at 100 ms per move (mean depth 10.3 instead of 7.6). An idea that *sounds* right for this game,
never reducing sacrifices, cost the whole gain ([experiments](experiments.md)).

Two entry points: `search()` finds the best move. `analyse()` gives every root move an exact score with a full window, which the styles need, and is about one ply less deep.

### A numba trap worth knowing

Self-recursive functions compiled with `cache=True` crash when they are loaded from the cache. The recursive ones here are compiled at every start,
and `_jumps()` uses its own stack so that it can be cached. Numba also does not notice changed *imported* constants: delete `__pycache__` after changing `MAX_PIECES`.

## 1.3 Evaluation

```
score(board) = table(board) + 100 * network(board)
```

**Table** (`eval_v1.npy`, 128 numbers): a value per square for men and kings, once for a full and once for an empty board, blended by the number of pieces `p`:

```
table = sum over pieces of  sign * ( full[kind, square] * p/16  +  empty[kind, square] * (1 - p/16) )
```

**Network** (`net_v6.npz`, 74,272 numbers):

```
input    128 = 4 piece kinds x 32 squares, each 0 or 1 (at most 16 are 1)
layer 1  a = clip(b1 + sum of rows w1[i] for the active inputs, 0, 1)      512 values
layer 2  c = max(0, b2 + a * w2)                                            16 values
output   c * w3                                                              1 value, in men
```

The first layer needs no multiplication: it adds up to 16 rows. That is why it can be wide while the rest is tiny, as in the
[NNUE](https://www.chessprogramming.org/NNUE) networks of chess engines. The Python engine computes it from scratch at every leaf.

The Rust engine (`engine/src/network.rs`) gets the same scores with less work, and takes networks 512 or 1,024 wide.
The one in use for Master in the newest version, `net_v7`, is 1,024 wide and has 8 output networks: four by the number of pieces, each with and without a king on the board.
The Rust engine runs in the browser, and as a faster program that also knows every 6-piece ending ([lab note 28](../lab-notes/28-native-engine.md)):

- **Kept sums.** Every depth of the search keeps the sums of `a` of its last position. A new position adds and takes away only the rows of the squares that differ:
  4.3 rows instead of about 10. The board turns around after every move, so the closer of two kept ones is used: the last at this depth, or the one two moves before.
- **Leave out zeros.** Half of the values of `a` are 0. The second layer goes through them in twos and skips a two of zeros (27% of them).
- **Remembered scores.** A quarter of the leaves were evaluated before. Such a leaf had no capture and a move then, so its moves are not generated again either.

How the loops of the Python engine are written matters as much as the width: adding four rows per sweep and keeping the second layer as 16 rows made scoring 59% faster at the same scores,
and only that made 512 wide affordable ([lab note 18](../lab-notes/18-bigger-network-and-teacher.md)). The network is worth far more than the time it costs. How it is trained: [next guide](training.md).

**The next design, in work.** On top of the 128 facts the first layer also sees three neighbouring squares of a diagonal, and shapes: groups of pieces that touch. Its neurons are multiplied in pairs, and there is a third layer.
Every part helped in matches, but together they are not yet the leap that the name v8 is kept for: [64](../lab-notes/64-patterns-in-the-network.md), [65](../lab-notes/65-a-large-network-faster.md), [68](../lab-notes/68-the-board-as-shapes.md).

## 1.4 Exercises

1. Remove the reductions (`REDUCE_AFTER = 99`) in a copy of the engine and measure it with `makhos/measure/search.py`.
2. How many bytes would a 6-piece table need? Which symmetry could halve it? (The board has none by reflection. Why?)
3. In `network.rs`, let the first layer also look at the kept sums two moves deeper. Do fewer rows change? Is it faster?
