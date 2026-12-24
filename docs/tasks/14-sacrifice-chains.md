# Task 14: sacrifices over several turns, forward and backward

**Owns:** `play/chains.py`, `tests/test_chains.py`, `data/chains*.json`, this file. Owner: main session. Request (user): "explore the multiturn sacrifice, forward and backward, for fun."

A **chain**: we offer a piece, the opponent has to capture, and we offer again (or capture back) until the win is proven by the exact table or nothing is left
to play. The opponent never gets a free move, and the chain has to work against every capture they can choose.

- **Forward:** solve positions from self-play and live games.
- **Backward:** from a won position, undo an opponent's capture (our piece comes back) and then our quiet move that offered it. Solve the result forward to
  prove it, and repeat. This composes positions like หมากกล.

## Log
