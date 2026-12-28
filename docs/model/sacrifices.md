# 3. Finding sacrifices

Captures are compulsory, so giving a piece away *moves the opponent's pieces for them*. That makes sacrifices the heart of Makhos, and a small search over
captures alone can find them exactly. This guide goes from the simplest question to composing puzzles.

| Thai / name | Meaning | Code |
|---|---|---|
| Exchange, sacrifice, combination | What the forced captures after a move cost and return | `makhos/play/sacrifice.py` |
| Shot | Give a piece, take two or more back in one move | `find()` in `makhos/play/umbrella.py` |
| ทิ้งร่ม (thing rom, "dropping the umbrella") | Let the opponent capture *into a king*, then take that king | `find_rom()` |
| Grand finale | Several forced offers in a row, ending in a capture of three or more | `find_grand()` |
| เซ่น (sen, "offering") | Give a piece and take *nothing* back: it opens a way, wins space or blocks a path | `makhos/play/sen.py` |
| Chain | Offer after offer until the win is proven | `makhos/play/chains.py` |

## 3.1 The common idea: search only what is forced

After an offer the opponent must capture. If we then have a capture, we must take too. Such a line has few branches, so it can be searched to its end in microseconds to milliseconds
where a normal search would drown. Every finder below is a minimax over this small tree:

- **we** choose the best continuation (max),
- **the opponent** chooses among their *captures* the one that hurts them least (min),
- a quiet move of ours is allowed only if it **offers something again**, so the opponent never gets a free move,
- the line ends when nobody can capture.

Because the opponent picks the best capture, a reported trick works against every legal capture, not just against the one we hope for. What the finders do *not* know is whether the final position is
good. That is always left to the real search ([3.7](#37-sound-or-just-pretty)).

## 3.2 Classifying a move: `makhos/play/sacrifice.py`

Play out the forced captures after each legal move and count men and kings (a king counts as 3) given and won.

| Kind | Condition |
|---|---|
| exchange | the same worth comes back |
| sacrifice | something is missing at the end, and **another move would have kept it** |
| loss | something is missing, but no other move would have kept more |
| combination | pieces are given first, and more comes back |

The difference between *sacrifice* and *loss* matters: someone who has to lose a piece anyway is not sacrificing. A move is `beautiful` if at some moment two pieces or a king are down.

## 3.3 Shot

From a self-play game, us to move:

```
start     offer     forced    take two
........  ........  ........  ........
........  ........  ........  ........
.......x  .......x  .......x  .......x
........  ........  ........  ..o.....
.x.x.x..  .x.x.x..  .x.x....  .x......
x.......  x...o...  x.......  x.......
...o.x..  .....x..  ...x.x..  .....x..
..o.....  ..o.....  ..o.....  ........
```

The offered man is captured from (4,5) to (6,3). That puts the capturing piece in front of our last man, with a free square behind it, and so two fall in one move.
Shots exist in about 1.4% of self-play positions, and were the best move in 67% of those.

## 3.4 ทิ้งร่ม

The side shown as `o` plays it:

```
start     offer     forced:   quiet:    forced:   take the
                    new king  2nd bait  lured out king + 1
.x......  .x......  .x......  .x......  .x......  .x......
..x.....  ..x.....  ..x.....  ..x.....  ..x.....  ..x...o.
.....x.x  .....x.x  .....x.x  .....x.x  .....x.x  .......x
o.......  o.......  o.......  o.......  o.......  o.......
.x.o....  .x.o....  .x.o....  .x.o....  .x.o.X..  .x.o....
x...o.o.  x...o.o.  ....o.o.  ....o.o.  ......o.  ........
........  .o......  ........  .......o  .......o  .......o
..o...o.  ......o.  ..X...o.  ..X.....  ........  ........
```

A new king stands on the edge row, **where nothing can jump it**. So a ทิ้งร่ม nearly always needs a second offer that pulls the king out. That is why `find_rom()` cannot stop after the first round of captures:
once a new king exists, it may add up to two more offers (`MAX_PULLS`), within 10 plies.

The program has to follow *which* piece became the king, also when that king captures on and changes squares. A line counts only if that king is really taken and no material is lost overall.
It exists in 0.6% of self-play positions, and is the best move in 40% of them.

> Our first version called every shot a ทิ้งร่ม. A Thai player noticed. If you program folk terms, ask someone who uses them.

**Predicting one.** `makhos/learn/umbrella.py` trains a small network to say whether a chance will come within the next moves (it was trained on shots). On held-out games it has an AUC of 0.79, against 0.66 for the number of pieces alone.
It is not used in play: small searches along likely replies ([styles](styles.md#steering)) turned out to be more direct. Whether the network would do better was not tested.

## 3.5 เซ่น

The opposite problem: nothing comes back, so forced captures cannot show why it is good. The test in `makhos/play/sen.py`:

1. The forced captures leave us with less material, and another move would have avoided that.
2. A search says we are still not clearly worse (at least -20 points).
3. Play 8 more plies with small searches on both sides: the material is *still* not back. A new king does not count as taking it back, since getting one through is often the point.

Playing a เซ่น whenever it passed that test cost Trickster 4.1% +/- 1.4%. Limited to those within 3 points of the best move it costs nothing (0.0% +/- 0.2%), and one game in ten has one.

## 3.6 Chains, forward and backward

A **chain** is a series of offers after which the win is *proven*: it ends in the endgame table (5 pieces or fewer) or with an opponent who cannot move.

### Forward: is there a chain from here?

```
solve(board, mine, offers, given):               returns pieces given, or -1 for "no chain"
    at most 5 pieces: use the table; not winning for us -> -1
    our turn:
        captures if there are any, else quiet moves that offer something (offers - 1)
        return the MAXIMUM over them             we want the longest show
    opponent's turn:
        no capture possible -> -1                they would get a free move: nothing is proven
        return the MINIMUM over their captures, or -1 if any of them escapes
```

The value is the number of pieces we give *at least*, against the defence that spoils the most fun. With the table at the leaves, the result is a proof (ignoring the 50-ply rule), not an estimate.

`python -m makhos.play.chains forward` tried 710,251 self-play positions and kept those that do not start with more material: **605 chains**.

### Backward: compose a chain

Long chains are rare in games. To compose them, start at the end, like a chess problemist, and undo moves:

1. Take a random position with 2 to 5 pieces that the table says is won.
2. **Un-capture:** pick an opponent's piece, move it back over an empty square, and put one of *our* pieces on the square it jumped. Undo a promotion too, if there was one.
3. **Un-offer:** move one of our pieces back one quiet step, or undo a capture of ours with up to three jumps.
4. The result is only a guess: perhaps the opponent now has another capture. **Run `solve()` forward on it.** Keep it only if the chain still works.
5. Beam search: keep the 16 best candidates, scored by pieces given minus 1.5 for each man we are ahead, and repeat.

Step 4 is the important one. *Undoing moves is easy to get subtly wrong; checking is easy to get right.* So generate freely and verify strictly.

Results (`docs/lab-notes/results/chains_*.txt`):

| Pieces given | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| Forward, 710,251 positions tried | 413 | 143 | 42 | 5 | 2 | 0 |
| Backward, 467,479 tried | (not kept) | 218 | 128 | 57 | 42 | 1 |

A chain giving three pieces, puzzle 11 of the web page. We start two men behind (a king counts as 3):

```
start     offer 1   forced    offer 2   forced    offer 3   forced
........  ........  ........  ........  ........  ...O....  ...O....
..o.....  ..o.....  X.o.....  X.o.....  X.o.....  X.......  ........
.....x..  .o...x..  .....x..  .....x..  .....x..  .....x..  .....x..
x.o.....  x.......  x.......  x.......  ........  ........  ........
.o.....x  .o.....x  .o.....x  .o.o...x  ...o...x  ...o...x  .......x
..o.....  ..o.....  ..o.....  ........  ..x.....  ..x.....  ..x.X...
........  ........  ........  ........  ........  ........  ........
......X.  ......X.  ........  ........  ........  ........  ........
```

Five pieces are left, and the table says: won.

### Backward for training

`makhos/learn/backward.py` uses the same idea for another purpose. It takes back 2 to 6 *quiet* plies from positions with a sound sacrifice, checks each step with the rules, and lets the engine play games from there.
There the opponent may have a better answer than walking into the trick, and that is exactly what the network should learn.

## 3.7 Sound, or just pretty?

A trick can win two pieces and still lose the game. So for every candidate the engine compares:

- the score of the best move from a deep search, and
- the score of the trick from a search of **the same depth**. Comparing different depths would favour the move that was searched less.

How much worse it may be is a matter of [style](styles.md). Only a proven chain skips this check, because the normal search may not see its end.

**Always the longest.** Trickster and Risky play the proven chain that gives the most pieces. In a test with 253 positions that have a chain of three or more, Trickster took the longest one every time.
Chains of two or more exist in 5% of self-play positions with more than 5 pieces.

**Real or a gift?** `makhos/play/forced.py` compares our winning chance before the opponent's last move, if they play their best, with the one the trick brings.
At most 5% more: the move before was no mistake, the trick is *real*. More: a *gift*. If the trick brings 5% *less*, the mistake is ours, and it is not `sound`.
It also measures `seen`, the search depth from which the sacrifice stays the choice, and `back`, the half-moves until the material is back.

## 3.8 Puzzles

`makhos/play/make_puzzles.py` turns chains into the web page หมากกล (`makhos/web/static/puzzles.html`). A puzzle needs exactly **one** winning first move: other moves must neither start a chain nor win according to a 150,000-node search.
All solutions are computed beforehand, with the defence that lasts longest, so the page needs no engine. `tests/test_puzzles.py` replays every solution with the rules and asks the table about every final position.

## 3.9 Exercises

1. Change `solve()` so that it returns the *shortest* chain. How often does it differ?
2. Backward search finds more long chains, but are they natural? Compare the number of kings in both files.
3. `find_grand()` takes at least three pieces in one move. Find the largest capture that can be forced from a legal position.
