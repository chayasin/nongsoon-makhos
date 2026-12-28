# 4. Play styles

The aim is an opponent people *enjoy*: strong, but tempting to beat. A weak engine is not that. It plays well and then drops a piece for no reason.
So one strong engine finds the best move, and a style may choose another move **that it likes better and that is still good enough**.

Code: `makhos/play/styles.py`, `choose(state, style, engine, nodes)`.

## 4.1 One loop for all styles

```
best, score = engine.search(board)
if at most 5 pieces: play exactly (4.4)
liked   = moves this style wants, most wanted first
liked   = those that pass the limits in a quick search of all moves
for each of the first 3:
    check it with a search as deep as the best move had
    if it still passes: play it
otherwise maybe steer (4.3), else play the best move
```

### Limits in winning chances, not points

Giving up 50 points is a lot in a level game and nothing when far ahead. So limits are in winning chances, `w = 1 / (1 + exp(-score / 40))`, with 40 fitted to real results by
`python -m makhos.measure.styles --calibrate`. A move with chance `w` may replace the best one with chance `w*` if

- `w* - w <= max_drop`; for some styles a smaller limit holds near equality and grows between 55% and 80%,
- `w >= min_chance`, so no style jumps into a lost game,
- a **proven win is exchanged only for another proven win** within 48 plies, and a move that loses by force is never chosen.

## 4.2 The six styles

| Style | Wants | Limits |
|---|---|---|
| Master | the best move | none given away |
| Trickster | ทิ้งร่ม, shots, big sacrifices, proven chains, เซ่น | 6% when level, up to 40% when far ahead |
| Risky | the same, and strange moves in between | 28% when level, 55% when ahead, never below 20% |
| Explorer | sound moves nobody expects | 10% and 22 points |
| Annoying | any real sacrifice | 12% when level, 30% when ahead |
| Rival | a close game | returns to a target score |

Against Master with equal nodes (50,000): Trickster 47.5% +/- 3.8%, Explorer 48.8% +/- 5.1% with 9 unusual moves a game, Risky 36.2% +/- 6.1%.
Being interesting costs Trickster and Explorer little; Risky pays for its gambling, as intended.

## 4.3 Techniques

### Steering

Waiting for a trick is passive. When there is none, Risky compares moves close to the best by the chance that one appears soon (`_prospect`):

```
P(reply)  = softmax of the opponent's replies by score (25 points worse = e times less likely)
prospect  = sum over replies of P(reply) * [a sound trick exists after it]
            and, where there is none yet, 0.8 * the best prospect one turn later
```

It leaves the best move only if this chance rises by at least 5%.

**Trickster asks for beauty instead of a yes or no** (`makhos/play/cool.py`, since 2026-12-25): how beautiful a trick can it expect within its next three turns, if the opponent plays
what looks natural? Compiled, this looks further and still takes less time, and gave 35% more beauty per game with no fewer wins ([lab note 20](../lab-notes/20-cool-search.md)).
It gives up at most 5% winning chance and 8 points near equality for it.

Two other ways of steering, by a model of what people overlook and by openings that breed tricks, brought no more tricks ([tried and rejected](../lab-notes/rejected.md)).

More steering did not bring more tricks, only more losses ([experiments](experiments.md)).

### Real sacrifices for strong players (tried, not in use)

A trick that is there only because the opponent has just blundered is a *gift*. Trickster was made to look 12 half-moves along the best play of both sides
for a sacrifice that comes *without* a mistake. It brought no more of them (+0.003 ± 0.052 a game) and took twice the time:
[lab note 52](../lab-notes/52-real-sacrifices.md). The code for it is not here.

### Unusual moves and pressure (Explorer)

A policy network trained by self-play says how *usual* each move is. Explorer considers moves with at most 35% of the probability of the most usual one. Among the sound ones it prefers those with much **pressure**:

```
pressure = sum over replies of P(a person plays it) * (winning chance that reply loses)
P(reply) is proportional to  policy network  *  how good it looks to a tiny search
```

High pressure means that the natural answer is a mistake.

### Adapting (Rival)

`makhos/play/skill.py` measures the average winning chance the player lost in the last 6 real choices, and turns it into a target score: from +25 for a player without mistakes to -70 for one who loses 20% a move, moved by another -30.
When Rival is more than 20 points above its target it gives something back, at most 60 points a move, preferably as a sacrifice. It never helps in a proven result.

With the test player (the engine at 3,000 nodes) that gives 32% wins, 43% draws and 25% losses for the player, against 3% wins against Master.
The player is a weak engine, not a person. How people experience it has not been measured.

## 4.4 Fun with perfect knowledge

With 5 pieces or fewer the table knows every result, so a style can be as playful as it likes *without risk*:

- **Won:** Trickster takes a sacrifice that still wins, or makes a detour towards one. Tested before the 5-piece table: 89 of 89 won endgames were still won, 76 of them with a trick.
- **Drawn:** choose the drawing move after which the most replies lose (`_trap`). 51% of replies lost, against 38% for a random drawing move.
- Results are never given away.

## 4.5 How to measure "fun"

Strength is one number; fun is not. What we count: tricks per game, unusual moves per game, the share of moves at which the game is still open, and the player's chance to win (`makhos/measure/styles.py`, `makhos/measure/fun.py`).
These are stand-ins. The best evidence so far is people laughing.

## 4.6 Exercises

1. Add a style in ten lines: one that always tries to get the first king. What does it need besides a list in `_liked()`?
2. Rival adapts to mistakes. Could it adapt to *thinking time* instead?
