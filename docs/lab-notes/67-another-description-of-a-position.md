# 67. Is there a better way to describe a position?

- **Question:** Do our networks miss something because we describe a position only as "this piece on this square"?
- **Answer:** Nothing large was found. Forced exchanges explain most of what is missing (2.7 to 5.3%), but a search of 1,000 positions sees them itself. Tempo, safe moves and reach explain 0.2 to 0.5% for the new networks, groups about 0.2%, odd or even nothing. Whole diagonals could not be judged this way.
- **Status:** done; one short training is proposed, nothing in use. The code for it is not in this repository yet
- **Topic:** Network and training
- **Code:** `docs/lab-notes/results/67-describe/`
- **Search:** description, position, tempo, opposition, odd or even, safe moves, groups, reach, leftover, residual, นิยามตำแหน่ง, จังหวะ

28 December 2026. ± is the 95% margin, with games as units. The owner's question: "we might start training what we call 'a position' wrong from the very start, it might have a much better way to define it."

## How it was measured

1. **Boards:** 92,798 boards of our own training games that no network was trained on, 7 pieces or more, nothing to take. Each has a score of a search of 50,000 positions with v7.1; 13,671 of them, not decided, got a new one of 1,000,000.
2. **Leftover:** winning chance by the search minus winning chance by the network without a search.
3. **Descriptions:** 156 numbers for each board, in families (below). Small boosted trees learn the leftover from 500,000 other boards. A game is never on both sides. Every family gets what the network said and the number of men and kings as well, so only what comes on top of that counts.
4. **Control:** the same numbers dealt out to the wrong boards.

| Network | Error against 50,000 | Against 1,000,000 |
|---|---|---|
| v7.1 | .1474 | .1836 |
| three in a row, third layer (`pair_third`) | .1380 | .1737 |
| the same, 2,048 wide (`wide_third`) | .1351 | .1718 |

## What each description explains

Share of the leftover (squared) in percent. **After a search:** the same, but for what is still wrong when the network has searched 1,000 positions. The search asks the network at its last positions, so the first columns count too, but what a short search finds by itself is worth less.

| Description | v7.1 | `pair_third` | `wide_third` | After a search: v7.1 | `pair_third` | `wide_third` |
|---|---|---|---|---|---|---|
| **Exchanges:** material after 1 to 3 quiet moves and all captures | 5.33 ± 0.51 | 3.28 ± 0.38 | 2.73 ± 0.33 | 0.02 ± 0.08 | 0.04 ± 0.08 | 0.06 ± 0.07 |
| **What must happen:** hanging, pinned, backed, forced captures, threats | 3.09 ± 0.42 | 1.71 ± 0.32 | 1.29 ± 0.26 | 0.41 ± 0.16 | 0.18 ± 0.14 | 0.19 ± 0.15 |
| **Safe moves:** how many moves offer nothing | 1.32 ± 0.22 | 0.47 ± 0.15 | 0.49 ± 0.13 | 0.36 ± 0.16 | 0.13 ± 0.14 | 0.12 ± 0.13 |
| **Tempo:** steps to a king, longest row of safe moves | 0.66 ± 0.16 | 0.42 ± 0.13 | 0.38 ± 0.12 | 0.49 ± 0.15 | 0.38 ± 0.14 | 0.33 ± 0.14 |
| **Who runs out first:** both sides play safe moves only, up to 14 half-moves | 0.74 ± 0.18 | 0.39 ± 0.14 | 0.37 ± 0.12 | 0.20 ± 0.13 | 0.18 ± 0.12 | 0.11 ± 0.11 |
| **Reach:** who is first on a square, free ways to a king, guards, kings' lines, long diagonal | 0.36 ± 0.11 | 0.19 ± 0.11 | 0.22 ± 0.10 | 0.32 ± 0.14 | 0.23 ± 0.13 | 0.07 ± 0.13 |
| **Groups:** number, size, shape, loose pieces | 0.19 ± 0.11 | 0.18 ± 0.11 | 0.16 ± 0.12 | 0.20 ± 0.13 | 0.11 ± 0.12 | 0.15 ± 0.12 |
| **Odd or even:** steps, safe moves, pieces | -0.02 ± 0.04 | -0.05 ± 0.04 | -0.02 ± 0.04 | -0.05 ± 0.07 | -0.03 ± 0.07 | 0.04 ± 0.06 |
| Exchanges and who runs out first | 6.43 ± 0.55 | 4.16 ± 0.43 | 3.43 ± 0.36 | 0.28 ± 0.13 | 0.21 ± 0.13 | 0.14 ± 0.12 |
| Control: wrong boards | -0.21 ± 0.07 | -0.23 ± 0.07 | -0.22 ± 0.08 | -0.36 ± 0.10 | -0.38 ± 0.11 | -0.18 ± 0.11 |

- Trees that learn from noise make things a little worse, so zero is not quite the neutral value. For a family with few numbers it is; for many numbers it is about -0.2 to -0.4.
- About 60 shares were tested. Those close to their margin prove nothing by themselves.
- **Against the judge with 1,000,000 positions no family is clearly above zero after a search** (tempo: 0.21 ± 0.29, 0.24 ± 0.25, 0.08 ± 0.24). There are too few of these boards to exclude 0.4%.
- Only correcting the scale of the network, without looking at the board, explains 3.2 to 3.5%. That is more than any description but the exchanges. It hardly changes which move is best.

**What the search explains.** Searching with the same network takes away 30 to 34% of the leftover with 100 positions and 60 to 63% with 1,000 (against the judge of 1,000,000: 25 to 26% and 49 to 52%). Next to that every description is small.

## Does the method work?

Partly, and this limits the answer.

- **Yes for facts that are few and count something.** v7.1 misses exchanges and safe moves; the new design sees part of them: 5.3 becomes 3.3 and 2.7, and 1.3 becomes 0.5. That was known from matches to be a real step.
- **No for tables with many rows.** The new design, mostly three in a row, lowers the squared error of these boards by 12%. Yet neither a sum of its table (-0.15 ± 0.12) nor a small network trained on the leftover with a million boards (-0.22 ± 0.20) found that in the leftover of v7.1. So the same tests with four in a row (-0.27 ± 0.12), blocks of 4x2 (-0.46 ± 0.12) and **whole diagonals (-0.15 ± 0.11) say nothing for or against them.** Only a real training does.

## The 30 worst boards

Chosen from the 13,671: all three networks wrong in the same direction, still wrong after 1,000 positions, no exchange within three moves, and the judge steady. Searches of 8,000,000 positions with v7.1 and with `wide_third` agreed on 29 of them. As the training games partly start from games of people, no board is shown here.

- **25 of 30 look level and are not.** The truth is a clear win (7) or loss (18), mostly with equal pieces (25 of all 30). Most are races. In the main line of 20 half-moves a new king appears in 90% of the 30, at half-move 12 in the middle, and the side that is better makes it first in 87%. Among 120 boards with as many pieces and a small leftover a new king appears in 63%. (Those were chosen for their small leftover and are mostly level, so the comparison is only a hint.)
- **5 of 30 are draws** to which the networks give a winning chance of about .9 or .1: few pieces, a king, and the weaker side gets a king too or cannot be caught.
- Counting does not show it: steps to a king, longest row of safe moves and number of safe moves are about equal for both sides on average. My reading of the lines, not counted: an exchange in the middle of the race wins or loses the step that decides.

This is the same as in [note 16](16-kinging-races.md) (lost by tempo) and note 30 (not public) (equal material, too hopeful). It is a calculation of about 12 half-moves, not a fact that can be read off the board. That is why the simple counts explain so little.

## Something else that was seen

**Two networks with the same recipe and another random start differ by .065; the average of the two has 4.9% less squared error than one of them** (`wide_third` and `pair_third`: 4.8% less than the better one). So a part of the leftover is chance in the training, larger than any description but the exchanges. Two networks in play cost twice the time. An average of the weights over the last part of one training costs nothing in play. The model of people is trained like that (`human.py`), this network never was; whether it brings any of this is not known.

## What could become an input

| Input | Kept up from move to move | Cost |
|---|---|---|
| **Safe steps:** "this man may step this way without offering a piece", 64 facts for each side | 6.7 on a board, 3.5 change with a move | With bits under 1 ns for each side in a loop over many boards (one board alone takes longer), men only, checked against the slow way on 18,085 boards; kings need a loop over their lines. Then 3.5 more rows on top of about 7.5: a rough guess is 10 to 15% of the speed |
| Longest row of safe moves, who runs out first | not possible, a small search each time | about 2 ms in Python for one board: far too much |
| Exchanges | the same | a search does it better |

First test of the safe steps in the small network: nothing (`pair_third` -0.13 ± 0.16, wrong boards -0.27 ± 0.14; `wide_third` -0.01 ± 0.14 and -0.16 ± 0.13). That test missed three in a row as well, so it does not decide.

## Decision

The description of a position was not wrong from the start. Nothing here calls for a new one.

1. **One short training, low hopes:** `lines+steps` against `pair_third` (short recipe of [note 64](64-patterns-in-the-network.md): 1.2 billion boards, lean, products, third layer), plus a twin of `pair_third` with another start. About 19 minutes of the card each. `lab.py` first needs the 128 facts as an input. Go on only below -2% squared error (two equal recipes differ by about 1%), then a match at equal time.
2. **The better bet, from the side finding:** the same recipe with an average of the weights over the last fifth of the training. Same cost, no cost in play.
3. **Not worth a training:** groups, odd or even, reach, rows of safe moves, exchanges as an input.

Whole diagonals are left to the trainings that are planned for them.

## What stays unsure

- **The judge is our own engine.** What v7.1 does not see even with 1,000,000 positions stays hidden here. As a check `wide_third` judged 2,931 boards with 1,000,000 as well: the two judges differ by .041 and see nearly the same leftovers. But both learned from the same games and scores.
- The 500,000 boards to learn from were in the training of the networks. Their leftovers are a little smaller there (`wide_third` .126 instead of .135), which can hide something. The first run, on held-out boards only, gave the same picture with smaller shares.
- Not tested: the last move and the moves since the last capture. They are not saved with the boards.
- The longest row of safe moves is counted up to 10 and with a limited search.
- A share of the leftover is not strength. Only a match decides.

## Run it again

The scripts are in `results/67-describe/`, the numbers in its `output.txt`. Order: `collect`, `label`, `mkfeats all`, `mkduel`, `run_nets`, `main1`, `ridge`, `look`, `afterlook`, `big`, `big_nets`, `big_facts`, `main2` (with `after` for the right half of the table), `stepfacts`, `small`, `worst`, `races`. They write into the folder they are started in.
