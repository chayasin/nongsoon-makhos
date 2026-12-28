# 34. Finding tricks on the graphics card

- **Question:** Does the graphics card help to find tricks?
- **Answer:** Yes: 3,650 ± 670 real ones per processor hour instead of 560 ± 220. The card is 2.5 times of that, asking the engine less is the rest.
- **Status:** a working tool, not used every day
- **Topic:** Trickster and beauty
- **Code:** `makhos/play/card.py`, `card_tricks.py`, `makhos/learn/card_search.py`
- **Search:** GPU, tricks, search, การ์ดจอ, หาท่าสวย

27 December 2026. Question, from the owner: looking for tricks in a huge number of positions sounds like work for the graphics card. Is it?

**Yes, about 6 times as many real tricks an hour as `forced.py`. But only 2.5 times of that is the card; the rest is asking the engine less often, and that also works without a card.**

## Where the time went

`forced.py`, one thread, 100 seconds: finding shots and ร่ม took 2% of the time. 87% went into engine searches, because in four of five positions some move offers a man and could be a เซ่น. A card that only finds faster would have saved nothing. So it also has to throw out the hopeless ones.

## Three steps

1. **The card** (`makhos/play/card.py`, `card_tricks.py`): all moves, the whole tree of offers and forced captures, and a shallow search of all moves judged by the same network. It proposes about 8% of the positions.
2. **A glance of the engine**, 2,000 positions: is the trick still near the best move, was the opponent's last move no mistake, does the material of a เซ่น really stay away?
3. **`forced.find`**, the definition itself.

## Is it right?

| Checked against the project's own code | |
|---|---|
| moves: 120,000 positions of random games and built ones, a third of the built pieces kings | 0 different |
| counts of positions to depth 6 from the start, depth 5 with kings | the same |
| scores of the network | at most 1 apart, by rounding |
| shots and ร่ม with their beauty, against `cool.tricks` | 157 of 157, none extra |
| offers, for เซ่น | 28 of 9,204 different: a man crowned and taken at once is counted differently |

## How much faster?

The three ways in turns, on fresh self-play positions, so that the load of the PC is the same for all. Real and sound by the definition of `forced.py`:

| | positions | found | an hour of processor time | an hour on the clock, PC busy |
|---|---|---|---|---|
| `forced.py` | 6,000 | 24 | 560 ± 220 | 320 |
| the new steps, without the card | 21,000 | 36 | 1,480 ± 480 | 720 |
| the new steps, with the card | 90,000 | 114 | **3,650 ± 670** | **1,800** |

- Of 1,000 proposals of the card about 23 are real and sound tricks; of 1,000 positions that pass the glance, about 190.
- In 45,000 positions that `forced.py` had looked at completely it found 69 of the 171: 16 of 28 shots, 1 of 2 ร่ม, 52 of 141 เซ่น. There are more positions than we can look at, so the number an hour matters more.
- Memory: 0.6 GB in use, 1 GB reserved. Training on the same card ran at 9,000 to 10,500 positions a second meanwhile, against 10,500 when the card was hardly used by us.

## Beautiful ones

Note 43: beautiful is several pieces given in a row, no way out, then a big capture. `makhos/learn/beautiful.py` asks the card for exactly that. The engine then follows **every** capture the opponent can choose (`makhos/play/trick_tree.py`) and drops a trick if any branch loses what the trick promised.

The search for these used positions from games of people, which are not part of the public version, and neither is the program for it.

"Way free" and "block" are rough rules (`makhos/play/point.py`): nobody of theirs in front of the man, at most one move that loses nothing.


## Lines that gave the win away

One of 37 earlier tricks was shown with a line that ended level. All 37 were checked, each move of ours against the best one, with 200,000 positions a move and the suspects again with 1,000,000. **10 of 37 give something away:**

- In four the trick is good and only the last capture lands on the wrong square (numbers 6, 11, 21, 34, counted from 0). In number 6 `27x4` takes three men and is level, `27x2` takes three and wins.
- In six a later sacrifice is a mistake (1, 4, 15, 17, 29, 36).

Likely reason: those lines were chosen by material alone, and two captures of three men look the same.

## Using the rules on the card for other things

```python
import torch
from makhos.engine.alphabeta import AlphaBeta
from makhos.play import card, card_tricks

torch.cuda.set_per_process_memory_fraction(3 / 8)        # before anything else: 3 GB of 8
engine = AlphaBeta()                                     # only for its weights; any net that load_net() reads
net = card.Net(engine.weights, engine.net)

b = card.load(boards)                                    # (n, 32) int8, seen by the side to move -> three int64 tensors: own, opp, kings
row, after, src, to = card.moves(b)                      # every legal move of every position; row: which position it belongs to
b2 = card.turn(after)                                    # moves() keeps the view of the mover; turn() before the other side moves
score = net(b2)                                          # evaluate(), hundredths of a man, for the side to move
value = card_tricks.scores(b, net, 2)                    # all moves 2 half-moves deep, then captures to their end
row, child, src, to, score, behind = card_tricks.moves_scored(b, net, 1)      # each move without a capture, and how far behind the best
boards = card.unload(b2)
```

- **Give many positions at once.** The card waits a little for every question, however small: 20,000 at once made 2,600 positions a second, 60,000 made 4,100.
- A side without a move: `card.moves` returns no row for it. `scores` counts it as lost (-20000 and a little more the later it comes).
- A capture that can be made in two ways to the same position is there twice, as in `tablebase.generate`.
- `split(work, b)` cuts a set into parts and halves a part that raises `TooBig` or runs out of memory. A tree is at most `ROWS` positions.
- Inside, every level of the tree is one set: `parent` says where each row came from, and values go up with `scatter_reduce`. Equal positions of one level are merged (`_once`).
- There is no alpha-beta: every move is searched. Depth 1 for all moves costs about as much as making them; depth 3 only 1,400 positions a second. It is a filter, not a replacement for the engine.
- The 5-piece table is not on the card, and repetitions and the 50-ply rule are not known there.
- Speeds, measured beside a training on the same card: network 6 to 7 million positions a second at 512 wide, `must_take` 12 million, captures 1.6 million, shot trees 2 million positions.

## Mistakes on the way

- The first version waited for the card dozens of times for each step of the tree and made 460 positions a second. Asking once for all directions, and 60,000 positions at once, made it 4,000.
- The shallow search did not see at its last level that a side without a move has lost. A test against a search written by hand found it.
- Two runs seemed to crash the engine. It was the time limit of the test script, which ended the engine a moment before the script itself.
- Speeds measured one after the other were useless: the same work took 17 seconds, then 54, because the PC was busy with other things. Hence the comparison in turns and by processor time.
- The first list of beautiful tricks was full of level positions where another move did just as well, and showed the same trick twice with two offers swapped. Hence "it brings something", and one trick for each board.

## Not done

New tricks from positions near those of games, and a run over the self-play games for `breeding.py`: stopped, the card is needed for other work. The programs for both are there except for making the nearby positions.
