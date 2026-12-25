# Task 14: sacrifices over several turns, forward and backward

**Owns:** `play/chains.py`, `tests/test_chains.py`, `data/chains*.json`, this file. Owner: main session. Request (user): "explore the multiturn sacrifice, forward and backward, for fun."

A **chain**: we offer a piece, the opponent has to capture, and we offer again (or capture back) until the win is proven by the exact table or nothing is left
to play. The opponent never gets a free move, and the chain has to work against every capture they can choose.

- **Forward:** solve positions from self-play and live games.
- **Backward:** from a won position, undo an opponent's capture (our piece comes back) and then our quiet move that offered it. Solve the result forward to
  prove it, and repeat. This composes positions like หมากกล.

## Log
- Forward: 710,251 self-play positions tried, 605 chains that do not start with more material, giving 2 to 6 pieces (`results/chains_forward.txt`).
- Backward: 467,479 candidates tried, 446 chains giving 3 to 7 pieces (`results/chains_backward.txt`). Undoing only our quiet moves was not enough; undoing our own
  captures of up to three pieces as well made the long ones possible.
- Every chain is checked by the forward solver, so a mistake in undoing can only lose candidates, not produce a false chain.
- Used by Trickster and Risky (`find_chains()`, task 12) and for the 32 puzzles of the web page. Explained in the [sacrifice guide](../sacrifices.md).

**Status: done.**
