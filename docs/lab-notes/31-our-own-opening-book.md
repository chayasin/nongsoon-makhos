# 31. Our own opening book

- **Question:** Can a book from our own search lead us around early mistakes?
- **Answer:** Not known yet.
- **Status:** open: the book grows, its value is not measured; off
- **Topic:** Engine
- **Code:** `makhos/learn/book.py`, `makhos/play/book.py`, `makhos/measure/book_match.py`
- **Search:** opening book, สมุดเปิดหมาก

27 December 2026. **Not finished: the book is small and its value is not measured yet.**

**Question.** He loses most games as the second mover, by mistakes at half-move 13 to 27. Can a book made only by our own search lead us around them, and what does it cost?

    python -m makhos.learn.book grow --net NET --book data/book.sqlite --minutes 90 --workers 1
    python -m makhos.learn.book show --book data/book.sqlite
    python -m makhos.learn.book export --book data/book.sqlite --out data/book.json
    python -m makhos.measure.book_match --book data/book.json --net NET --games 2000 --out games.jsonl

## How it grows

- A graph of positions, always seen by the side to move. The same position by another move order, or with the colours exchanged, is one node.
- Each step takes the position closest to being played, searches every move of it with 500,000 positions, and passes the scores back.
- Closest: the fewest points over the moves from the start. A half-move costs 2, each point the opponent gives up costs 1, each point we give up costs 3. So the opponent plays everything sensible, and we only our best move, or another within 2 points at an extra cost of 4.
- Our moves are also judged by how narrow the path behind them is: a position where only one move holds costs us 6 points, two moves 2 points, and less the further away it is.
- A score beyond 150 is tried by the proof search. Lost, won and held are then facts, whatever the search said.
- Positions with a king are not expanded. Without kings nothing can be repeated, so the graph has no circles.
- The first 300 steps or so were spread over three plans and followed more of our moves. That got wide, not deep: 2 to 3 of our moves in a row, while we lose games at our 7th or later. Since then all steps go to the second mover after 24-21 (`--plan`).
- No moves, books or tables of another engine and no games of people were used. Do not train on this file: positions of the test games occur in it.

## Master

`choose(state, 'master', engine, book=Book('data/book.json'))`. Without `book` nothing changes; no other style looks at it. It chooses among moves within 6 points of the best, better ones more often, so that it is not the same every game.

## Cost

A step is about 6.5 searches, or 3.2 seconds of a free core: about 1,100 steps in an hour of one free core. On the PC of that evening, with twice as many engines as threads, two threads made 300 to 500 steps an hour. The first try with 2 million positions for each move made about one step a minute in each thread and was dropped.

## Still to do

Shape of the book after a few hundred steps, the match with and without it, how much deeper it sees than a normal search, and its value for each hour of growing (`--steps N` exports the book as it was after N steps).
