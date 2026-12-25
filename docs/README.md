# Study guide

How the project works, in enough detail to rebuild it. Read in this order:

| # | Guide | Question it answers |
|---|---|---|
| 1 | [Engine](engine.md) | How are 145 million endgames solved, and how does the search work? |
| 2 | [Training](training.md) | How does the engine learn its evaluation from its own games? |
| 3 | [Sacrifices](sacrifices.md) | How do you find ทิ้งร่ม, shots, เซ่น and long chains by program, forward and backward? |
| 4 | [Play styles](styles.md) | How can a strong engine be fun to play against without playing nonsense? |
| 5 | [Experiments](experiments.md) | What worked, what failed, and how do we know? |
| 6 | [Case study: a network that could only raise the score](network-that-could-only-say-yes.md) | How do you find a hidden fault in training? |

Reference: [architecture](architecture.md) (files and API), [workflow](workflow.md) (commands), [lab notes](lab-notes/README.md) (raw logs with every
measurement), [past bugs](history/debug_history.md).

## Notation used everywhere

- **Board:** the 32 dark squares as `int8[32]`, always from the side to move, which moves towards row 0. `1` own man, `2` own king, `-1` / `-2` the opponent's.
  `index = row * 4 + column // 2`.
- **Changing sides** is one line: `child = -after[::-1]`. No code needs to know whose colour it is.
- **Action:** `source * 32 + target`, 0 to 1023. Two capture routes can share one action, so the search works on resulting boards, not on actions.
- **Ply:** one move by one side. **Node:** one position visited by the search.
- **Score:** hundredths of a man for the side to move. `20000 - n` means "wins in n plies"; anything beyond +/-15,000 is proven.
- **Diagrams:** `o` / `O` our man / king, moving up; `x` / `X` theirs, moving down; `.` empty. Boards side by side are successive positions.
- **`54.4% +/- 1.6%`:** score in a match (a draw is half a point) with its 95% margin.

## Rules as implemented (`makhos/engine/rules.py`)

8 men a side on the first two rows. Men move and capture diagonally forward. Capturing is compulsory, with a free choice between captures, and a capture
continues as long as it can. A man that reaches the last row becomes a king and its turn ends. Kings slide any distance and, when capturing,
land on the square directly behind the captured piece. No legal move loses. Draw: 50 plies without a capture or a man's move, or a threefold repetition.
