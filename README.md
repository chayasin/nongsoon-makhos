# น้องศูนย์ (Nong Soon): a makhos player who would rather be beautiful than perfect

> One straight line to the goal: that is Master. น้องศูนย์ draws endless wiggly ones, and sometimes loses elegantly. That's the fun.

**Play him: [nongsoon.chayasin.com](https://nongsoon.chayasin.com)** (free, no account, from Thailand). To run him on your own computer: [install](#run-him-yourself).

## 1. A perfect opponent is boring

Makhos (หมากฮอส) is Thai checkers: 8 men a side, taking is compulsory, kings fly. Between two perfect players it is thought to be a draw. A machine that never loses is easy to respect and no fun to play.

So น้องศูนย์ has another goal: **play beautifully, and be beatable.** He is made for people who like makhos, not for tournaments. What he loves is the sacrifice, above all **ทิ้งร่ม**: he lets you capture your way to a king, and then takes that king.

This is from one of his test games. He is `o` (`O` is his king) and moves up the board:

```
 he to move                four gifts later          one capture

  O   .   .   .             O   .   .   .             .   .   .   .
.   .   x   x             .   .   x   x             .   .   .   .
  .   .   x   x             .   .   .   .             .   .   .   O
x   .   .   .             .   .   .   .             .   .   .   .
  o   o   .   o             .   .   x   .             .   .   .   .
.   .   .   .             .   x   .   .             .   .   .   .
  x   .   o   .             x   .   x   o             x   .   .   o
.   .   .   o             .   .   .   .             .   .   .   .
```

He gives four men, one after another. Each must be taken. Then his king takes five pieces in one move: `18-15 13x22 32-28 11x18 27-23 18x27 20-16 12x19 1x12`. Whatever you answer on the way, he wins. In a collection of 832,300 games between people nobody had played this idea to its end.

*But how does a machine know that this is beautiful, and not just that it wins?*

## 2. Teaching a machine what is beautiful

**First he had to be strong.** A sacrifice is only beautiful if it works.

- **He searches.** He looks many moves ahead and follows every capture to its end ([engine](docs/model/engine.md)).
- **He judges** with a small network that says who stands better. The one in use is 512 wide; the newest is 1,024 wide.
- **He knows the endings.** All 145 million positions with 5 pieces or fewer are solved exactly, and on the training PC every position with 6.

**He learns from himself.** Quick games against himself, a network trained on them, then a match against the network in use. A new one must win **two** matches at **equal time** ([training](docs/model/training.md)). That rule has saved us several times: one network won 54.3%, and then 49.8%.

| Step | Score against the one before, equal time |
|---|---|
| Search instead of the first, AlphaZero-like networks | the best of those scored 1.2% ± 2.4 against it |
| The first small network | 63.7% ± 3.1 |
| `net_v4`, `net_v5`: chosen starts, more games | 55.2% and 54.1%; 53.9% and 55.3% (± 1.6 to 2.0) |
| `net_v6`: 512 wide | 54.3% ± 1.6 and 54.3% ± 1.7 |
| `net_v7`: 1,024 wide | 54.5% and 55.5% ± 1.5 |
| Master with `net_v7`, a faster engine and 6-piece endings, against Master before | 59.0% and 58.9% ± 1.4 |

±: 95% margin. 50% means equally strong. There is no reliable rating against people yet.

**Then he had to learn what สวย is.** The words come from the players: **ร่ม**, the king that is let in and taken; **เซ่น**, a man given for nothing you can see at once; and the difference between a **forced** line and one that is only **lucky**, because it needs a mistake. The programs that find them are explained in [sacrifices](docs/model/sacrifices.md).
The owner of the project then rated tricks, without being told what kind they were. The favourites: several pieces given in a row, no way out, a big capture at the end. A small formula learned that taste: pieces given + 1.5 x pieces taken, + 2.5 if it also wins. On answers it had not seen it ordered 79 to 90% of the pairs as he did (few pairs, [note 43](docs/lab-notes/43-what-the-owner-finds-beautiful.md)).

**One engine, several characters** ([styles](docs/model/styles.md)):

| Character | How he plays |
|---|---|
| **Trickster** | น้องศูนย์ himself. Plays soundly until a ทิ้งร่ม, a shot or a big sacrifice works, and steers towards them: 35% more beauty a game, no fewer wins ([note 20](docs/lab-notes/20-cool-search.md)) |
| **Master** | The strongest move, nothing else |
| Rival | Adapts so that the game stays close |
| Explorer, Annoying, Risky | Unusual moves; sacrifices whenever they are nearly free; gambles |

**What failed** is written down as carefully ([the whole list](docs/lab-notes/rejected.md)). Best-first search lost (46.3% ± 1.4). Teaching the small network by a large one gave too little (51.7%, then 50.4%). And several ways to get *more* beautiful tricks brought none: chosen openings, building patterns of pieces, a model of what people overlook. The lesson: he already plays about 9 of 10 of the sound, beautiful tricks that come up. There are simply few of them.

*Now he is strong and has taste. Is he any fun to play against?*

## 3. Then he meets people

Not by himself: new players lost too often at first. So he has to fit the player ([the game](docs/app/the-game.md)):

- **Level.** He guesses how strong you are from your moves and results, and plays about as well. When he plays weaker he does not hand you pieces. He looks less far, like a person who is not paying attention.
- **Variety.** Moods that last for days, a memory of the games you beat him in, other traps when you have seen through the old ones, and words that fit what happens on the board.
- **Chance.** He gambles on purpose, so there is always something to find. When you find it, the game shows it: a brilliant sacrifice gets its **!!**.

You find a board with a chat, clocks, a report after the game, and the game as a short video to share. It works on a phone, and offline after the first visit. After a few games อาจารย์ศูนย์, his teacher, may sit down instead. He is Master.

**In test, not public yet:** a gentler start for new players, the stronger อาจารย์ศูนย์ with `net_v7` and all 6-piece endings, and an opponent who means to win, but closely.

*All of that thinks on your phone, not on a server. How does it fit?*

## 4. Making it run everywhere

**One engine, two places:** on the training PC it makes 41 million positions an hour by playing against itself, in the browser of a phone it plays with you. It is written in Rust and compiled twice: as a program, and as WebAssembly for the browser. The Python version is the readable one, and the tests compare the two.

- **Small.** The exact endings with 6 pieces shrank from 2.6 GB to 17.7 MB, and every one of the 2.4 billion positions was compared: none wrong ([note 29](docs/lab-notes/29-compact-six-pieces.md)).
- **Faster with the same moves.** Training games are made 2.7 times as fast as before, and every recorded search still gives the same answer ([note 56](docs/lab-notes/56-the-same-moves-faster.md)).
- **Tested.** Rules, search, tricks and characters, in Python and in Rust.
- **Beta before public.** Each change goes to a closed test site first. Only what passes all tests, and has been played there, goes public. The site is a set of files; the games are thought out on your device.

**What is here:** the engine in Python and Rust, the training, the characters, a simple local page, and the notes. **What is not:** the code of the website, and all games of people. Training data from real games is not part of this repository. Some files here did learn from them: `models/makhos_iter_162.pt`, and, less directly, `net_v7` and the patterns of pieces in `groups.npz`: the engine's games behind those two often began at positions that people had reached ([training](docs/model/training.md#25-do-it-yourself)).

### Run him yourself

Python 3.12 or older, on Windows, Linux or a Mac. On Linux and Mac write `venv/bin/` instead of `venv/Scripts/`; on Windows set `PYTHONUTF8=1`.

```bash
python -m venv venv
venv/Scripts/pip install -r requirements.txt
venv/Scripts/python -m makhos.engine.tablebase                        # the endings: once, 216 MB, 10 minutes with 4 threads, about an hour with 1
venv/Scripts/python -m uvicorn makhos.web.server:app --port 8000      # then open http://127.0.0.1:8000
```

If the very first start stops with `BrokenProcessPool`, start it again: several processes then compile the same code at once, which can crash one of them. It happens only until everything is compiled.

That page has all characters and หมากกล, puzzles of up to 7 sacrifices in a row. It is simpler than the website, and there Master plays with `net_v6`. The newest network, `net_v7`, needs the Rust engine: `RustEngine(net='makhos/engine/weights/net_v7.npz')` in `makhos/engine/rust.py`, or `--net` in a match ([workflow](docs/engineering/workflow.md)).

### Train him, change him

| I want to | Page |
|---|---|
| train a network and prove that it is better | [training](docs/model/training.md#25-do-it-yourself) |
| build the fast engine, run the tests, measure a match | [workflow](docs/engineering/workflow.md) |
| find the file that does X | [code map](docs/engineering/code-map.md), [architecture](docs/engineering/architecture.md) |
| know whether an idea was tried | [lab notes](docs/lab-notes/README.md), [tried and rejected](docs/lab-notes/rejected.md) |
| read how it all works | [documents](docs/README.md), in the order of this page |

What changed lately: [changelog](CHANGELOG.md). License: [MIT](LICENSE).
