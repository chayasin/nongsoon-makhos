# 44. Groups of pieces, as people see them

- **Question:** Do some groups of pieces always make a trick possible?
- **Answer:** Yes: the corrected groups work on 99% of new boards. A building move brings a sound trick next turn 19.8% ± 1.4 of the time, another move 1.6% ± 0.4.
- **Status:** proven; building them brought nothing ([47](47-building-groups.md))
- **Topic:** Trickster and beauty
- **Code:** `makhos/learn/groups.py`, `group_checks.py`
- **Search:** groups of pieces, patterns, กลุ่มหมาก

27 December 2026. The owner's idea: a person does not remember the board, but groups. "Some position (a group of pieces, not the whole board) will always be able to make a sacrifice with 2 takes."

**First test.** Take a position where a man can be given and two or more captured at once. Change every square, one at a time, and see whether it still works. The squares that matter are the group. Then look for the same group on boards that were not used.

- 16,811 boards of our own games gave 416 such chances. A group needs about 7 squares: 2 of ours, 2 of theirs, 3 empty (medians of the 53 commonest groups).
- On other boards these 53 groups were found 1,257 times. **The exchange worked 904 times (72%)**; some of the groups worked every time or nearly (30 of 30, 42 of 43).
- Of 466 that worked and were checked, **339 (73%) were also sound**: at most a quarter of a man worse than the best move (20,000 positions).

So "always" is true for some groups; for others another piece still matters. Two weak points: only one square was changed at a time, so pairs of pieces that matter together are missed, and the 416 chances gave 411 different descriptions, so they must be merged. The same boards moved sideways or up were not joined either.

Known from psychology: strong chess players remember a position as familiar groups ("chunks").

**What it is for:** Trickster could see that a group is one or two moves away and build it, which is what was missing: he plays good tricks, but they are seldom on the board. Also for teaching, for how hard a trick is to spot (a rare group is harder), and as input for a network.

# Second test: corrected groups

27 December 2026, evening. **The idea holds.** A corrected group works on 99% of new boards. A building move, one that puts a group on the board, brings a sound trick at the next turn 20% of the time; another move, which is just as good, 1.6%. Whether Trickster gets more tricks from it is **not tested**: he already looks three turns ahead for tricks, so he may play many of these moves today.

    python -m makhos.learn.groups learn --minutes 40 --out groups.npz        # our own games of round 15 (many begin at positions of people), 270,673 boards
    python -m makhos.learn.groups test --groups groups.npz                   # 5 files that were not used
    python -m makhos.measure.group_book seen|near --groups groups.npz --history HISTORY --minutes 12
    python -m makhos.measure.group_checks cost|sound|after --groups groups.npz --history HISTORY --net NET

## How a group is corrected

1. Take a board with the trick and change one square at a time. What breaks the trick is a condition: this square must be ours, theirs, empty, or "not theirs" and so on.
2. Fill all other squares from other boards. Where the trick now fails, take the changes back one by one until only those are left that cause the failure. Forbid the commonest cause. Again, until 99% work.
3. Equal groups are added up; a special case joins the general group; the same group elsewhere on the board, or with left and right exchanged, is one **shape** (squares that must be ours, theirs or empty decide; the exceptions such as "not theirs" may differ).

Only positions without kings and without a capture on the board. The trick has to work against every capture.

## Do they work on new boards?

| Family | On how many new boards | Groups | They stood | Worked | Of all such tricks, a group explains | Opponent cannot take back |
|---|---|---|---|---|---|---|
| Give 1, take 2 or more | 1.8% | 1,495 | 2,134 times | **99.0%** | about 9 of 10 | 53% |
| Give 2 or more, take 2 or more | 4.1% | 8,094 | 2,559 | **99.1%** | about 6 of 10 | 68% |
| ทิ้งร่ม: give 3 or more, take 3 or more | 0.5% | 1,700 | 123 | **100%** | about 1 of 4 | 41% |

47,118 boards from other games. Several come from one game, so the certainty is less than the counts suggest. "Works" means that the pieces are won back, not that the move is good: with the engine (at most a quarter of a man worse than the best move, 20,000 positions) 58% of 150 were sound for the first family, 20% of 150 for the second, 23% of 35 for ร่ม.

**Few shapes, as people say.** The 1,495 groups that give one man are 651 shapes, and the 10 commonest shapes make up 52% of the tricks. For the second family it is 28%, for ร่ม 26%, both counted in their 1,500 commonest groups: the longer the trick, the more it needs the whole board.

## The ten commonest groups

A from, B to, o ours, x theirs, . empty, - not theirs, + not ours, * not empty; blank: anything. We move up. "Places": how many groups of the 500 commonest are this shape. "Sound" from at most 40 boards.

**1. Give 1, take 2 or more, 10-15.** 49 places, learned 850 times. New boards: stood 377, worked 371, no taking back 149, sound 26 of 40.

```
1
2     +
3       .
4     x   x   +
5       B   -   -
6     *   A
7       o   +
8     o
```

**2. Give 1, take 2 or more, 6-9.** 54 places, learned 936 times. New boards: stood 260, worked 256, no taking back 139, sound 22 of 40.

```
1
2
3   +
4     +   .
5           x   x
6         +   B
7           A   *
8         o
```

**3. Give 1, take 2 or more, 7-11.** 23 places, learned 241 times. New boards: stood 95, worked 93, no taking back 61, sound 27 of 40.

```
1
2             +
3   +
4     +       .
5   x   -   x
6     B   -   +
7       A
8     o
```

**4. Give 1, take 2 or more, 15-18.** 11 places, learned 243 times. New boards: stood 69, worked 69, no taking back 9, sound 24 of 40.

```
1
2         .
3   +   x   x
4     -   B
5   +   A   o
6     +   o   -
7   +       *
8
```

**5. Give 2 or more, take 2 or more, 14-18.** 4 places, learned 180 times. New boards: stood 50, worked 50, no taking back 40, sound 17 of 40.

```
1
2     +
3       x
4 .       B
5   x   o   A
6     -   o   +
7       +
8         o
```

**6. Give 2 or more, take 2 or more, 13-17.** 43 places, learned 482 times. New boards: stood 49, worked 49, no taking back 22, sound 7 of 40.

```
1
2             .
3           x   -
4     x   *   B
5   .   .   +   A
6     *   *   -
7           o
8     o       o
```

**7. Give 2 or more, take 2 or more, 16-19.** 10 places, learned 157 times. New boards: stood 40, worked 40, no taking back 16, sound 4 of 40.

```
1
2     +   +
3   -   x   +
4     B   .   .
5   A       x
6     o   -   -
7       +
8     o
```

**8. ทิ้งร่ม, 15-18.** 3 places, learned 8 times. New boards: stood 6, worked 6, no taking back 3, sound 1 of 6.

```
1
2 -       .   +
3       x   x   x
4     -   B   -
5   +   A   o
6     .   .   .
7       *   *
8     o
```

**9. ทิ้งร่ม, 15-18.** 3 places, learned 9 times. New boards: stood 4, worked 4, no taking back 0, sound 0 of 4.

```
1           -
2     .   +
3   +   x   x   x
4     +   B   .
5   +   A   o
6     .   .   .
7           *
8         o
```

**10. ทิ้งร่ม, 14-18.** 1 places, learned 10 times. New boards: stood 3, worked 3, no taking back 0, sound 0 of 3.

```
1
2 .   +   +   .
3   x   x   x
4     -   B   +
5   +   o   A
6     .   .   .
7   +   *
8         o
```

## Limits

- Only our own games were used for learning. The files of that round still grow, so the "new" files are not the same in every run: the table of families used 47,118 boards, the soundness and the ten groups 41,453.
- For ร่ม the counts are small.

**Next, not started:** a small bonus for building a group in Trickster, in paired games.
