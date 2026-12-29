# 5. Experiments: what worked, what did not

Failures are listed as carefully as successes: they save the next person time.

## How we measure

1. **Matches, not feelings or losses.** An engine, network or style is adopted because it wins games.
2. **Pairs.** Each starting position is played twice with colours exchanged. The margin is computed from pairs, since two games from one position are not independent:
   `1.96 * std(pair means) / sqrt(pairs)`.
3. **Random openings.** The engine is deterministic, so without them all games would be the same.
4. **Equal time.** Equal nodes shows how good an evaluation is; equal time shows whether it is worth its cost. Only the second decides.
5. **Confirm.** Trying five candidates at a 95% margin will crown a lucky one now and then. The winner plays a second match with new openings.
6. **Whole games are held out**, never single positions.

About 2,400 games are needed to see a difference of 2%. With 60 games the margin is about 7 to 10%, enough only for big effects.

## Worked

| Idea | Effect | More |
|---|---|---|
| Alpha-beta instead of neural network + tree search | network scored 1.2% against it | [06](../lab-notes/06-deep-search.md) |
| Learned values per square | 83.1% +/- 2.9% against hand-written ones | [06](../lab-notes/06-deep-search.md) |
| Small network on top | 63.7% +/- 3.1% at equal time | [08](../lab-notes/08-network-evaluation.md) |
| Late move reductions and null windows | 61.2% +/- 2.7% at 100 ms | [06](../lab-notes/06-deep-search.md) |
| 5-piece instead of 4-piece table | 53.7% +/- 2.5% from openings | [13](../lab-notes/13-mid-late-game.md) |
| Rounds 6 and 7: chosen starts and more data | 54 to 55% each, confirmed twice | [13](../lab-notes/13-mid-late-game.md) |
| Ten times the nodes | 74.1% +/- 6.4% | `lab-notes/results/ten_times_nodes.txt` |
| 512 wide (`net_v6`) | 54.3% twice | [18](../lab-notes/18-bigger-network-and-teacher.md) |
| 1,024 wide with 8 experts (`net_v7`) | 54.5% and 55.5% +/- 1.5% | [training](training.md#23-all-rounds) |
| Judge the moves first, then choose the depth | 51.3% +/- 0.9% | [36](../lab-notes/36-smarter-search.md) |
| Three in a row as inputs (not in use yet) | 53.7% +/- 0.8% and 51.9% +/- 0.6% at equal time | [64](../lab-notes/64-patterns-in-the-network.md) |
| Shapes beside them (not in use yet) | 51.9% +/- 0.8% and 50.8% +/- 0.6% at equal time | [68](../lab-notes/68-the-board-as-shapes.md) |
| Searching for beauty | 35% more beauty a game | [20](../lab-notes/20-cool-search.md) |
| Six times the nodes when slightly worse | lost games 67 -> 57 of 95 | [16](../lab-notes/16-kinging-races.md) |

## Did not work

The first rounds, with what we learned. The complete list, with the newer ones: [tried and rejected](../lab-notes/rejected.md).

| Idea | Result | What we learned |
|---|---|---|
| Never reduce sacrifices in the search | 51.3% instead of 56.8% | It sounds right for this game and costs the whole gain |
| A second round of square values | 51.0% +/- 3.5% | 128 numbers were full |
| Round 4: more data of the same kind | 48.6% +/- 3.0% | More is not better if it teaches nothing new |
| 256 wide network | better per node (56.7%), worse per second (47.1%) | Compare at equal time |
| Round 5 | 54.3%, then 49.8% in the second match | Without the second match we would have adopted noise |
| Round 8: games from blind spots | 49.8% twice; 49.9% +/- 0.9% on the blind spots themselves | The labels come from the engine that has the blind spot ([16](../lab-notes/16-kinging-races.md)) |
| A network only for positions with 5 to 11 pieces | same error as the general one | Specialising adds no information |
| More steering for Risky | 27 to 31% instead of 36%, and no more tricks | Forcing tricks mostly loses |
| Every allowed เซ่น | -4.1% +/- 1.4% | Limit it to nearly free ones |
| Preferring hard replies (`pressure`) | +1.5%, then +0.6% +/- 1.0% | At most a small gain; kept because it costs nothing |

## Mistakes in our own measurements

- **"The player beats Master in 6% of games"** was false: random openings had started some games already lost. Check that starting positions are level.
- **Styles compared on different positions.** Slow styles had finished fewer games, and so different ones. Fix the positions, not the time.
- **Scores hide behaviour.** An engine finding the first win instead of the quickest gave a man away and nearly ran into the draw rule. Test behaviour in real games, not only scores.
- **A training fault looks like a bad idea.** Round 8 first lost 32 to 68 although its data was fine: the network could only raise scores ([case study](network-that-could-only-say-yes.md)). Fit several times before judging the data.
- **A search judging a search** shares its blind spots. In the [lost game](../lab-notes/16-kinging-races.md), a normal search called the losing plan nearly level (-12); 40 times the nodes said -116.

## Open questions

- Do blind spots shrink when a much deeper search labels them?
- How strong is the engine against the best people? No reliable rating exists.
- Are the difficulty levels right for real beginners?

## Reproducing

Every row above names its notes, with the commands. Raw outputs are in `docs/lab-notes/results/`. Timings depend on the machine (here a 12-thread CPU and an RTX 3060 Ti), often with other jobs running at the same time.
