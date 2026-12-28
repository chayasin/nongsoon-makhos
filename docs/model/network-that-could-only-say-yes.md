# 6. Case study: the network that could only raise the score

A training bug that hid for seven rounds, looked like bad luck, then like a limit of wide networks. It is a good exercise in finding faults in
neural networks, because the wrong explanations were all reasonable. File: `makhos/learn/nnue.py`. Raw numbers: [lab note 17](../lab-notes/17-output-signs.md).

## 6.1 What we saw

Round 8 added 1.6 million positions to 14.6 million. The new network lost to the old one, **32.2% +/- 1.7%** over 1,608 games. The training log had already shown it:

| | Error against the search, held-out games |
|---|---|
| Network in use (`net_v5`) | 0.1274 |
| New network | 0.1489 |

"Error" is the root mean square difference between two winning chances: the network's, and that of a 10,000-node search.

## 6.2 The wrong explanations

| # | Explanation | Test | Result | Verdict |
|---|---|---|---|---|
| 1 | The new positions are bad | Fit the same data again with other random starts | 0.1261 and 0.1266 | wrong |
| 2 | One unlucky start | Fit a 512-wide network twice | 0.1451 both times | not the whole story: it can happen every time |
| 3 | Dead neurons | Count how often each of the 16 final neurons is on | 60% of boards on average in the good network, 13 to 17% in the bad ones | true, but a symptom |
| 4 | Learning rate too high | A quarter of it | 512 wide: 0.1465. 192 wide: 0.1500, now broken as well | wrong |

The clue was in the list of errors. Good networks had about 0.126, bad ones 0.145 to 0.150, and **there was nothing in between**. Ordinary bad luck gives a spread. Two separate groups mean
one specific thing either happens or does not. So we stopped changing settings and looked for a property that divides the groups exactly.

## 6.3 The cause

The network corrects the table evaluation:

```math
\text{score} = \text{table} + 100 \sum_{j=1}^{16} v_j \, z_j, \qquad z_j = \max(0,\; u_j \cdot a + c_j) \ge 0
```

Every `z` is zero or positive. So the *sign* of the output weight `v_j` decides for good whether neuron `j` can raise or lower the score. If all 16 are positive, the correction can never be negative.

| Network | Output weights + / - | Correction below 0 on | Error |
|---|---|---|---|
| `net_v5` | 12 / 4 | 44% of boards | 0.1274 |
| Refits (3) | 13 / 3, 12 / 4, 15 / 1 | 43% | 0.126 to 0.128 |
| Round 8, first fit | **16 / 0** | **0%** | 0.1489 |
| 512 wide | **16 / 0** | **0%** | 0.1451 |
| Low learning rate, 192 and 512 | **16 / 0** | **0%** | 0.1500, 0.1465 |

**Why the neurons were off.** On about 40% of boards the score should go down. The best such a network can do there is add nothing, so it learns to switch all neurons off.
The dead neurons were the network's *answer* to the problem.

**What it means on the board.** It could never say "this looks level, but it is bad for you", which is the very thing round 8 was meant to teach.

## 6.4 Why all the signs were equal

The output weights started at exactly zero, a common trick: training then begins with exactly the table evaluation. The gradient of an output weight is

```math
\frac{\partial L}{\partial v_j} \;\propto\; -\,\mathbb{E}\big[(t - \hat y)\, z_j\big]
```

At the start `z_j` is random but never negative, and `t - y` is on average slightly above zero (+0.017: the table is a little too pessimistic). So nearly all 16 gradients point the same way.
Adam makes it worse: it divides by the size of the gradient, so even a tiny common push moves every weight by a full step.

We counted signs in the first steps of ten runs with each start (raising / lowering neurons):

| Start | After 1 step | After 1,000 steps | Runs with no lowering neuron after 1,000 steps |
|---|---|---|---|
| All zero | 14 to 16 / 0 to 2 | 14 to 16 / 0 to 2 | **4 of 10** |
| Half +0.1, half -0.1 | 8 / 8 | 8 / 8 | 0 of 10 |

It is decided in the first steps, before anything has been learned.

**Why it cannot escape.** To become negative, `v_j` has to pass zero. Near zero, the neuron's own weights get almost no gradient, because that gradient is multiplied by `v_j`. And where the score is
too high the neuron is switched off, so `z_j = 0` and `v_j` gets no gradient from exactly the boards that would pull it down.

**One lowering neuron is enough.** Good networks had only 1 to 4 of them. The networks we adopted (`net_v3` to `net_v5` were checked) had 3 to 5, by luck: the trap was there all along.

## 6.5 The fix

Keep the useful property (start as the table) without the equal signs: make 8 pairs of identical neurons with opposite output weights. Each pair adds up to zero.

```python
l2.weight[8:], l2.bias[8:] = l2.weight[:8], l2.bias[:8]
l3.weight[0, :8], l3.weight[0, 8:] = 0.1, -0.1
```

The two halves get opposite gradients and separate at once. `tests/test_nnue_fit.py` checks three things: the untrained network equals the table, it has 8 neurons of each kind, and lowering
neurons survive training on data in which every score should rise.

**Does it work every time?** Three random starts per size on the same data:

| Size | Error with the old start | Error with the new start | Raise / lower (best) |
|---|---|---|---|
| 192 wide | 0.126 or 0.149, by luck | 0.1261, 0.1264, 0.1262 | 8 / 8 |
| 512 wide | 0.145 both times | 0.1196, 0.1191, 0.1196 | 9 / 7 |

Two other cures also worked at 512 wide: random output weights of both signs (0.1191), and a small leak in the ReLU that fades out during training (0.1193).
With the leak the weights still started at zero, and 3 of 16 became negative: a neuron that is never fully off keeps a way back.

**Did it make the engine stronger?** Not yet. The repaired wide network judges better, and pays for it with speed (394,000 instead of 582,000 positions per second in this match):

| 512 wide against `net_v5`, 1,608 games each | Score |
|---|---|
| Same number of positions searched | **55.7% +/- 1.7%** |
| Same time | **49.9% +/- 1.6%** |

So the fault had also hidden the truth about wide networks: they *are* better per position. To use one, the first layer has to become cheaper, by updating only the squares a move changes.

## 6.6 What to take from it

1. **Look at the training log before playing matches.** Compare with the network in use *on the same positions*: adding data changes the held-out games too.
2. **Look at how results are spread.** Two groups with a gap mean a hidden switch, not noise.
3. **A fault that comes and goes with the random seed is still a fault.** Trying several starts hides it. It does not repair it.
4. **Ask what the network is unable to express.** One line, `(v > 0).sum()`, said more than all the settings we changed.
5. **Separate symptom and cause.** Dead neurons are the textbook explanation. Here they were the consequence.
6. **Zero initialisation is only safe if the signs can still become different.** An output bias, a leaky ReLU, or neurons in opposite pairs each remove the trap.

## Exercises

1. Set all output weights to zero again in `_fit_once` and run `fit --tries 5`. How many starts end with 16 / 0? Does the error alone tell you which?
2. Add an output bias instead of the pairs. Does it cure the problem fully, or only on average? (Think of what a negative constant plus raising neurons can express.)
3. In the first layer the output is limited to 0..1 and the second-layer weights have both signs. Why is there no such trap there?
