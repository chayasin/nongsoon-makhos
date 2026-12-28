# 17. Networks that could only raise the score

- **Question:** Why did a training run give a network that lost 32 to 68?
- **Answer:** It could only raise scores. A paired start and three tries repaired it. 512 wide wins per position (55.7%) and draws at equal time (49.9%).
- **Status:** in use
- **Topic:** Network and training
- **Code:** `makhos/learn/nnue.py` (`fit`)
- **Search:** output signs, dead neurons, 512 wide, training fault

Explained step by step in the [case study](../model/network-that-could-only-say-yes.md). Here are the measurements. Data: all 16,192,881 positions of rounds 1 to 8, 807,389 of them held out.
All fits: 30 epochs, batches of 8,192, one-cycle rate up to 4e-3 unless noted. Raw output: `results/output_signs.txt`.

| Network | Start of the output weights | Error against the search | Final neurons on (mean) | Raise / lower |
|---|---|---|---|---|
| `net_v5` (192) | zero | 0.1274 | 60% | 12 / 4 |
| Round 8, first fit (192) | zero | 0.1489 | 17% | 16 / 0 |
| Round 8, refit 1 (192) | zero | 0.1261 | 47% | 13 / 3 |
| Round 8, refit 2 (192) | zero | 0.1266 | - | 12 / 4 |
| 512 wide, two starts | zero | 0.1451, 0.1451 | 13% | 16 / 0 |
| 512 wide, rate 1e-3 | zero | 0.1465 | 18% | 16 / 0 |
| 192 wide, rate 1e-3 | zero | 0.1500 | 23% | 16 / 0 |
| 512 wide, leak of 0.1 fading out by 70% of training | zero | 0.1193 | 40% | 13 / 3 |
| 512 wide | random, both signs | 0.1191 | 38% | 8 / 8 |
| 192 wide, three starts | pairs +0.1 / -0.1 (adopted) | 0.1261, 0.1264, 0.1262 | - | 8 / 8 |
| 512 wide, three starts | pairs +0.1 / -0.1 (adopted) | 0.1196, 0.1191, 0.1196 | - | 9 / 7 |

**Decision:** the paired start is now in `fit`. `net_v5` stays, because the wide network only draws at equal time.

| 512 wide against `net_v5`, 1,608 games each | Score |
|---|---|
| Same number of positions searched | **55.7% +/- 1.7%** |
| Same time | **49.9% +/- 1.6%** |

## One hard position: move 13 of the lost game (note 16)

12 pieces, 8 legal moves, time to finish each depth:

| Depth (plies) | `net_v5` | 512 wide |
|---|---|---|
| 10 | 0.09 s, 60,423 positions | 0.10 s, 45,061 |
| 12 | 0.16 s, 108,529 | 0.69 s, 327,456 |
| 14 | 0.26 s, 191,218 | 1.10 s, 517,923 |
| 16 | 0.95 s, 689,537 | 3.13 s, 1,478,712 |
| 18 | 4.12 s, 3,053,050, score -67 | 12.68 s, 6,005,283, score -51 |

About 1.5 times the time per position, and here also twice the positions, which differs from position to position. From depth 12 both choose the losing push; a far deeper search scores it -116.
Width alone does not cure this blind spot.

## Error by number of pieces (`net_v5`, 300,000 held-out positions)

| Pieces | Share of the data | Error |
|---|---|---|
| 2-5 | 2.2% | 0.100 |
| 6 | 15.0% | 0.124 |
| 7 | 13.0% | 0.110 |
| 8 | 14.9% | 0.132 |
| 9-10 | 20.5% | 0.136 |
| 11-12 | 13.6% | **0.147** |
| 13-16 | 20.7% | 0.112 |

The endgame is not the weak part; 8 to 12 pieces are. Speed: 603,000 positions per second with 192 wide, 425,000 with 512.
