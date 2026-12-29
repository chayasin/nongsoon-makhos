# Study guide: what we built, and why

Written on 29 December 2026, for anybody who wants to understand น้องศูนย์ from the ground up. You need no machine learning for steps 1 to 4.

**How to use it.** Eight steps, in order. Each has the idea in a few lines, what to read, and questions to check yourself; the answers are at the end. If you have only half an hour, read "The whole thing in one page" and step 8.

## The whole thing in one page

1. **He searches.** From the board he tries moves, answers, answers to the answers, and picks the move whose worst case is best. That is the engine.
2. **He cannot search to the end,** so at the last position he needs a judgement: who stands better? A small neural network gives it, in hundredths of a man.
3. **Near the end he knows.** With 5 pieces or fewer (6 for Master on the PC) every position is solved and looked up.
4. **He teaches himself.** He plays millions of quick games. The network learns to say at a glance what a search found out slowly. A better network makes better games, and so on.
5. **A new network must prove itself** in two matches at equal time. Lower error is not enough. This rule has saved us many times.
6. **Trickster is the same engine with a taste.** Finders look for ทิ้งร่ม, shots and เซ่น; the engine checks that they are sound; he plays them if they cost little.
7. **The goal is fun, not perfection.** So we also measure real tricks a game, variety and beauty, not only points.

```
   games against himself --> positions with a score --> network learns --> two matches at equal time
            ^                                                                    | won both?
            +---------------------------- the new engine <-----------------------+

   the engine --> Master (best move)
              \-> Trickster (finders + taste + chance), and the other styles
```

## Step 1. The words

Read: [rules and words](words.md).

| Word | In plain words |
|---|---|
| **Position, node** | one board; the search counts how many it looks at |
| **Ply, half-move** | one move of one side |
| **Score** | hundredths of a man for the side to move: +100 is about one man ahead |
| **Real trick** | a sacrifice that is good against best play, and needs no blunder just before |
| **Gift** | a trick that is there only because the other side has just blundered |
| **Error** | how far the network's judgement is from a long search. Lower is better, on paper |
| **Equal nodes, equal time** | both sides may look at the same number of positions, or may think equally long. Only the second is fair to a slow network |
| **51.9% ± 0.8** | the score in a match, and how far chance alone can move it (95 times of 100). If 50 lies inside the margin, nothing is shown |
| **Random, level openings** | games that start after a few random moves, or from positions of people that are about even |

*Check yourself:* (a) A network wins 50.7% ± 0.8. Is it better? (b) Why can a network be better at equal nodes and worse at equal time?

## Step 2. How he thinks

**Idea.** Alpha-beta search: once one answer refutes a move, the other answers need not be looked at. Late moves get a shallower look first. Captures are followed to the end, and because taking is compulsory, forced lines cost almost nothing. That is why he sees sacrifices so deep.

Read: [engine](model/engine.md), 1.2 first, then 1.1. Then [note 36](lab-notes/36-smarter-search.md): cleverer searches, most of which failed.

Try it (project folder, on Windows with `PYTHONUTF8=1`). It shows how deep he sees from the first position:

```python
import numpy as np
from makhos.engine.alphabeta import AlphaBeta
start = np.array([-1] * 8 + [0] * 16 + [1] * 8, np.int8)      # theirs, empty, ours
engine = AlphaBeta()
for nodes in (1_000, 10_000, 100_000, 1_000_000):
    action, score, depth, seen = engine.search(start, nodes)
    print(f'{nodes:>9,} positions: depth {depth}, score {score}, from square {action // 32} to {action % 32}')
```

We got depth 5, 10, 14 and 17: a thousand times the work brings 12 half-moves more.

*Check yourself:* (c) Why does ten times the work not give ten times the depth?

## Step 3. How he judges

**Idea.** The network gets 128 yes-or-no facts ("our man on square 12"). The first layer only adds rows of numbers for the facts that are true. After a move few facts change, so few rows are swapped. That trick, NNUE, comes from computer chess and makes a wide network affordable.

Read: [engine](model/engine.md) 1.3, then [note 18](lab-notes/18-bigger-network-and-teacher.md) for why speed and size belong together.

The networks so far:

| Name | What was new | Where it is |
|---|---|---|
| `net_v6` | 512 wide | `makhos/engine/weights/`, in use for Trickster and on the website |
| `net_v7` | 1,024 wide, 8 "experts": the last layers depend on how many pieces are left and whether there is a king | `makhos/engine/weights/`; needs the Rust engine |
| **v7.1** | the same design, more positions, longer training: 52.7% ± 0.5 and 51.5% ± 0.6 against `net_v7` | not in this repository yet |
| **v8** | does not exist yet. The name is kept for a leap: 55% against v7.1 in both kinds of openings | in work, step 7 |

*Check yourself:* (d) Why is a network that is twice as wide not simply better?

## Step 4. What he knows for certain

**Idea.** Start with finished positions and work backwards: a position is won if one move leads to a lost one for the other side, and so on until nothing changes. All 6-piece endings, 2.4 billion positions, fit into 17.7 MB.

Read: [engine](model/engine.md) 1.1, then [note 29](lab-notes/29-compact-six-pieces.md).

*Check yourself:* (e) Why did we not go on to 7 or 8 pieces?

## Step 5. How he learns

**Idea.** Each training position has two teachers: the score of a search, and how the game ended. The network learns a mix, 70 to 30.

Read, in this order:

1. [training](model/training.md) 2.2 and 2.3: the data, the target and all rounds
2. [note 13](lab-notes/13-mid-late-game.md): why it matters where the games start
3. [note 56](lab-notes/56-the-same-moves-faster.md): how the games are made fast

Two detective stories, both worth reading in full:

- [A network that could only say yes](model/network-that-could-only-say-yes.md): it lost 32 to 68, and the data was fine.
- [Note 58](lab-notes/58-the-network-that-was-cut.md): the best network lost because it was damaged on its way into the engine.

*Check yourself:* (f) Why do we keep whole games apart for testing, and not single positions?

## Step 6. What makes Trickster Trickster

**Idea.** The best move is found first. Then he may play another one that he likes better, if it costs little winning chance. What he likes comes from the finders and from the ratings of the project's owner.

Read:

1. [sacrifices](model/sacrifices.md): how ทิ้งร่ม, shots and เซ่น are found
2. [styles](model/styles.md): how much he may give up for beauty
3. [note 43](lab-notes/43-what-the-owner-finds-beautiful.md): what the owner finds beautiful
4. [note 53](lab-notes/53-why-real-tricks-are-rare.md): **real tricks are missing on the board, not overlooked.** The most important finding for Trickster

**The owner's ideas, and what became of them**

| Idea | Result |
|---|---|
| People see groups of pieces; some always allow a sacrifice ([44](lab-notes/44-groups-of-pieces.md), [47](lab-notes/47-building-groups.md)) | True: they work on 99% of new boards. Building them on purpose brought no more tricks |
| Take every gain, even 5% ([56](lab-notes/56-the-same-moves-faster.md)) | Together 2.7 times as many training games an hour |
| Makhos deserves its own data structure ([66](lab-notes/66-papers-on-faster-networks.md)) | Counted for whole diagonals: no gain in speed |
| Perhaps the position is described wrongly from the start ([67](lab-notes/67-another-description-of-a-position.md)) | No sign of it. Extra facts explain almost nothing new |
| See the board as shapes ([68](lab-notes/68-the-board-as-shapes.md)) | **Yes, a small gain:** about 51.3% at equal time on top of "three in a row". Better play, not more speed |

*Check yourself:* (g) A trick wins, but only because the opponent has just blundered. Does it count as a real one?

## Step 7. Where the front is: v8

**What v8 has that v7.1 has not:** it sees three squares in a row on a diagonal, it multiplies pairs of neurons, it has a third layer, and now it also sees shapes.

Read: [note 64](lab-notes/64-patterns-in-the-network.md), [note 65](lab-notes/65-a-large-network-faster.md), [note 68](lab-notes/68-the-board-as-shapes.md). The code of v8 is not in this repository yet.

**Where it stands.** The best v8 network that has played v7.1 scored 54.9% ± 0.8 from random openings and 52.3% ± 0.7 from level ones. The newest one, with shapes and a long training, is finished but **has not played v7.1 yet**.

**What we learned**

- Almost twice as many boards of the same kind brought nothing. The next guess is better scores for the boards we have.
- The error misled us several times. For close candidates only a match decides.
- Level openings end in a draw about half the time. Even four times the thinking brings v7.1 only 54.3% there, so the 55% is a very high bar.

*Check yourself:* (h) Why might deeper scores help when more positions did not?

## Step 8. How we know that something is true

This is what carries over to any other project.

Read: [experiments](model/experiments.md), then browse [tried and rejected](lab-notes/rejected.md).

1. **Test the thing you care about.** Games, not error; tricks, not points alone.
2. **Win twice.** One network won 54.3%, then 49.8%.
3. **Change one thing at a time,** against a twin that is otherwise the same.
4. **Always give the margin.**
5. **Do not test on what you chose with.** New openings for the proof.
6. **Suspect good news.** A first match for shapes gave 61%: the opponent had been damaged by mistake.
7. **Write failures down.** The list of rejected ideas is one of the most useful pages here.

*Check yourself:* (i) You try 20 useless ideas, each with a 95% margin. How many will look different from zero by chance?

## Finding your way in the code

| You want to see | Open |
|---|---|
| the rules | `makhos/engine/rules.py` |
| the search, readable | `makhos/engine/alphabeta.py` |
| the search, fast | `engine/src/lib.rs`, network in `network.rs` |
| how a style chooses | `choose()` in `makhos/play/styles.py` |
| ทิ้งร่ม, เซ่น | `makhos/play/umbrella.py`, `sen.py` |
| training | `makhos/learn/nnue.py` |

Every file in one line: [code map](engineering/code-map.md). Looking for one topic: [index of the lab notes](lab-notes/README.md).

## Answers

- (a) Not shown. 50 lies inside the margin (49.9 to 51.5).
- (b) It judges better but takes longer for each position, so in the same time it sees fewer.
- (c) Each further half-move multiplies the number of lines. Depth grows with the logarithm of the work.
- (d) It is slower, and a larger network needs more positions or it learns the boards by heart.
- (e) Each further piece makes the table many times larger, and the owner's rule is: the clever and fun way, not a table of everything.
- (f) Neighbouring positions of one game are almost the same. With single positions the test would leak into the training.
- (g) No. It is a gift: nice, but the opponent made it.
- (h) The network can only learn what its teacher knows. If the scores of short searches are the limit, more of them do not help. This is a guess; the test has not been made.
- (i) About one.
