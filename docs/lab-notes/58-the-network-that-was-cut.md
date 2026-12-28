# 58. The network that was cut on its way into the engine

- **Question:** Does the engine play with the same network that was trained?
- **Answer:** Not always. Writing a network for the engine cut its large weights: a little in `net_v7`, much in networks trained longer. Storing them with fewer places behind the point keeps them whole.
- **Status:** a repair is written and measured, but it is not in this version yet: `trimmed` still cuts
- **Topic:** Network and training
- **Code:** `integers`, `trimmed` in `makhos/learn/fast.py`, `engine/src/network.rs`
- **Search:** trimmed, overflow, 16 bits, quantization, clipping, integer weights

28 December 2026

## How it was noticed

A network that was trained longer than the others, with a lower error, lost its match clearly. That does not fit together. So the network in the match could not be the one from the training.

## What went wrong

Training uses numbers with many places behind the point. The engine uses whole numbers, because they are faster. So each weight of the first layer is multiplied by 1,024 (10 bits) and rounded.

For each neuron of the first layer the engine adds up the weights of the pieces on the board. This sum is kept in 16 bits, which hold at most 32,767. Divided by 1,024: **a sum may be at most 32.** To be safe on every board, `trimmed` cuts the largest weights of each neuron that could go beyond.

The idea was that the score hardly changes, because the engine counts everything above 1 as 1 anyway. The mistake in that: a large plus and a large minus often cancel each other. If one of them is cut, the sum is wrong also where it is small.

Weights grow in training, and with more training they grow further:

| Network | Largest possible sum | Neurons over 32 |
|---|---|---|
| `net_v6` | 29.5 | 0 of 512 |
| `net_v7` | 58.7 | 230 of 1,024 |

## The repair

Multiply by less, and cut nothing. With 9 bits (x 512) sums up to 64 fit, with 8 bits (x 256) up to 128. The later layers are scaled the other way, so the score stays the same. The weights get coarser, which costs far less than cutting:

| Network | Winning chance changed by, before | After | Bits |
|---|---|---|---|
| `net_v6` | 0.0004 | 0.0004 | 10 |
| `net_v7` | 0.0040 | 0.0007 | 9 |

Root mean square on 2,000 boards of random games; 0.01 is one point in 100. The speed is the same.

The matches that `net_v7` won stay true: it won them with the cut file. It only was a little weaker than it could be.

## Not checked

The browser with such a file, and how much stronger `net_v7` gets.

**Lesson.** The error of the training says nothing about the network that plays. Measure the file that the engine really reads.
