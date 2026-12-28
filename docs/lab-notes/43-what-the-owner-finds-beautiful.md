# 43. What the owner finds beautiful

- **Question:** Which tricks does the owner find beautiful?
- **Answer:** Several pieces given one after another, no way out, then a big capture (สวยจัด). Quiet เซ่น only if their point is soon seen.
- **Status:** in use: the owner's taste is the measure for beauty
- **Topic:** Trickster and beauty
- **Code:** `makhos/play/taste.py`, `makhos/play/forced.py` (`grand`), `makhos/play/point.py`
- **Search:** beautiful, taste, rating, สวยจัด, เฉยๆ, หมอนรอง

27 December 2026. The owner watched 30 tricks without being told their kind, and rated them สวย, เฉยๆ or ไม่สวย. Words such as สวยจัด count as one step more.

| Kind | How many | สวยจัด | สวย | เฉยๆ | ไม่สวย |
|---|---|---|---|---|---|
| New ร่ม and shots | 16 | 9 | 6 | 1 | 0 |
| Quiet เซ่น from our own games | 9 | 0 | 4 | 2 | 3 |
| Ordinary tricks | 5 | 0 | 3 | 2 | 0 |

## What it shows

- **Beautiful = several pieces given in a row, no way out, then a big capture.** Seven of the nine สวยจัด give four pieces first; eight capture three or more at the end.
- **A free choice for the opponent takes beauty away** ("สวย ถ้าฝ่ายตรงข้ามกินผิดตัว", three times). Correlation with the rating: free replies -0.76, biggest capture +0.73, given before the first capture +0.56.
- **A เซ่น must show its point.** The three ไม่สวย are all เซ่น where nothing visible comes back ("งง ตามันมีอะไรพิเศษ").
- **"หมากแปลก":** beautiful, but from a position that would hardly arise. A trick should come from a natural position.

## The three remarks "if they capture the wrong piece", checked

- Two of them win against either capture. The page showed only one, so it looked like luck. **Show the other capture too.**
- In the third (a เซ่น) the other capture is just as good for the opponent: no trap there.
- In one of the first two (14-10, 6x15, 20-16...) the line shown ends level, although the position after the first exchange is won. The line shown is not the best one: it must be looked at again.
- "สวยแต่แพ้": a man down at the end, but the engine sees a draw.

## A first score

Three numbers (pieces given first, biggest capture, free replies), fitted with each trick left out in turn: 82% of pairs in the owner's order. **Most of that is telling the new tricks from the others: inside the new ones it is 55%, hardly better than guessing.** The features were also chosen after seeing the answers. So it is a filter for now, not a judge between two beautiful tricks. It was not compared with today's score, so step 4 of the plan is not passed yet.

Next round: only good tricks, with both captures shown, and two side by side ("which one is more beautiful?").

## Correction, the same evening

All 37 new tricks were checked move by move (1,000,000 positions a move). **27 hold, 4 only needed another square for the last capture (corrected), and 6 give the advantage away on the way: they no longer count, so 31 new tricks remain.** The cause: lines were chosen by pieces won, not by the engine's judgement.

## Second round: which of two is more beautiful

27 December 2026, late evening. 26 pairs of checked tricks. 17 decided, 9 "the same" (often "beautiful, both").

22 pairs were ร่ม and shots, 15 of them decided. What the preferred one had more of:

| | more | less | the same |
|---|---|---|---|
| **Advantage after it** (engine) | **9** | **0** | 6 |
| Pieces given | 5 | 2 | 8 |
| Biggest capture | 2 | 0 | 13 |
| Depth at which the engine first sees it | 7 | 5 | 3 |
| Pieces on the board | 8 | 7 | 0 |

- **A trick that also wins is more beautiful** than one that only saves a draw. ("จบชนะด้วย เพิ่มความสวยไปอีก".) Looked at eight properties, so this one needs a check with new pairs, but 9 to 0 is clear.
- **Hard to see** is the reason given most often (4 times). The depth of the engine does not measure it (7 to 5): it follows captures at once, people do not.
- **ร่ม beats a shot** of the same size ("ร่มเท่เสมอ"), above all with a king that captures far.
- An obvious structure takes beauty away: "you see at once that three will fall".
- A turnaround is beautiful ("เกมพลิก"). An odd position is not.
