# น้องศูนย์ (nongsoon-makhos): a Thai checkers AI

An AI for Makhos (Thai checkers) that is strong, but also fun to play. One strong engine, several play styles,
and a web page to play against it and to solve sacrifice puzzles (หมากกล). What changed lately is in the [changelog](CHANGELOG.md).

## Play

In the project folder, on Windows:

```bash
python -m venv venv
venv/Scripts/pip install -r requirements.txt
venv/Scripts/python -m makhos.engine.tablebase
venv/Scripts/python -m uvicorn makhos.web.server:app --port 8000
```

On Linux or a Mac use `venv/bin/` instead of `venv/Scripts/`. The third command makes the endgame table
(`data/tablebase_5.npy`, 216 MB, about 10 minutes) and is needed only once. The last one takes about 20 seconds to start.
Then open <http://127.0.0.1:8000>. The page and the API share this address, and every visitor gets their own game.

| Style | How it plays |
|---|---|
| Master | The strongest move it can find |
| Explorer | Sound moves that few would expect |
| Annoying | Gives pieces away whenever it can get away with it |
| Trickster | Normally, until a ทิ้งร่ม, a shot or a big sacrifice works. Prefers winning with a trick, even if it takes longer |
| Risky | Gambles on tricks even when they may lose the game, and plays strange moves in between |
| Rival | Adapts to how well you play, so that you always have a chance to beat it |

Difficulty is separate from style: it is the number of positions the engine may look at (300 to 500,000).
The levels are guesses that have not been tested on people.

## How strong is it?

- The deep-search engine is far stronger than the project's neural networks. `iter_171` (40 simulations, 83 ms per move)
  scored 1.2% +/- 2.4% from openings and 10.0% +/- 7.5% from middle games against it (50,000 nodes, 63 ms per move).
- With ten times the nodes it scores 74.1% +/- 6.4% against itself.
- The current evaluation network was trained in seven rounds; the latest beat the one before with 55.3% +/- 1.7% at equal time.
- Against Master with equal nodes, Trickster scored 47.5% +/- 3.8% and Explorer 48.8% +/- 5.1%: being fun costs little.
- There is no reliable rating against people yet.

Methods and all results, including what failed, are in the [experiments](docs/experiments.md).

## Study it

The **[study guide](docs/README.md)** explains the technical side in detail, with formulas, pseudocode and real positions:

- [Engine](docs/engine.md): 145 million endgames solved exactly, alpha-beta search, and a small network as evaluation
- [Training](docs/training.md): how the engine learns from its own games, round by round
- [Sacrifices](docs/sacrifices.md): finding ทิ้งร่ม, shots, เซ่น and chains of up to 7 sacrifices, forward and backward
- [Play styles](docs/styles.md): strong, but tempting to beat
- [Experiments](docs/experiments.md): what worked, what did not, and how we measure

## Other documents

| File | Contents |
|---|---|
| [docs/workflow.md](docs/workflow.md) | Setup, tests, training, measuring, and putting the web app online |
| [docs/architecture.md](docs/architecture.md) | How the parts work and fit together |
| [docs/history/debug_history.md](docs/history/debug_history.md) | Past problems and their fixes |
| [docs/roadmap.md](docs/roadmap.md) | What comes next, in which order, and why |
| [docs/lab-notes/](docs/lab-notes/README.md) | Every experiment with its command, result and decision |
| [docs/history/pipeline_flow.md](docs/history/pipeline_flow.md) | Diagrams of the first version (v0.1) |
| [docs/history/](docs/history/) | How the project began |

## License

[MIT](LICENSE)
