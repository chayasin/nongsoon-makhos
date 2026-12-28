# The game: how he fits the player

The website is a project of its own and its code is not part of this repository. This page tells the ideas behind it; the engine it runs is the one in [`engine/`](../engineering/architecture.md).

- **Level.** He guesses how strong a player is from every game, and plays about as well, not quite the same every day. The levels were measured by letting them play each other, to about 60 points. They are no ratings against people.
- **Playing worse, but like a person.** A weaker น้องศูนย์ is the same one who sometimes does not look properly and gambles. He does not hand over pieces: he looks less far, so his mistakes are punished two or three moves later, where they are hard to see.
- **Variety.** Moods that last for days change his style, not his strength. He goes on to another kind of trap when one has been seen through, and he does not lose the same game twice.
- **Words that fit.** One state for all feelings, so that face, mood and words agree, and a memory of what he has said. The chat has no language model, and nothing typed leaves the page.
- **Chance.** Bait is offered on purpose. A sacrifice of the player that is as good as the best move, and not to be expected at that level, gets its **!!**.
- **What did not work:** moves that are merely hard to answer. They make the game harder, not closer.

**How the engine runs there.** Rust, compiled to WebAssembly, in a worker, so that the page never freezes. A phone without fast vector instructions gets a second build. The endings with 5 pieces are 18.2 MB and load beside the game. After the first visit the game works without a connection.
