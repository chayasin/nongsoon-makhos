# Lab notes

"Did we try X?" One line for each note, by topic. **Dropped things with their numbers and the reason: [rejected.md](rejected.md).**

This page is made by `python docs/make.py` from the first lines of each note (question, answer, status, topic, code, search words) and from `about.md`. Change those, not this page.
Raw outputs are in `results/`, which `rg` skips unless you name it: `rg -uu X docs/lab-notes/results`. Missing numbers are notes about the website or about games of people, which are not public.
Older notes name files as they were then; the [code map](../engineering/code-map.md) has today's.

## Engine

| Note | About | Answer | Status |
|---|---|---|---|
| [06](06-deep-search.md) | Deep-search engine as the new base | Yes, by far: the best network scored 1 to 16% against it. It is the base of everything since. | in use |
| [16](16-kinging-races.md) | Losing level positions | Lost by tempo, without one big mistake. Thinking longer lost 57 instead of 67 of 95 games; round 8 brought nothing (49.8% twice). | in use (thinks longer when it slips); training round 8 rejected |
| [28](28-native-engine.md) | The engine as a program that knows every 6-piece ending | 1.3 to 1.4 times the browser version, the same moves. Knowing 6 pieces scores 52.5% ± 1.1 from openings. | in use |
| [31](31-our-own-opening-book.md) | Our own opening book | Not known yet. | open: the book grows, its value is not measured; off |
| [36](36-smarter-search.md) | Smarter searches | Judging first: 51.3% ± 0.9. Best first loses clearly: 46.3% ± 1.4 at the root, trees less. | in use for Master: judge first; best-first search rejected |
| [56](56-the-same-moves-faster.md) | The same moves, faster | Training games 2.7 times (4.57 instead of 1.67 million positions an hour); Master in the browser 1.10 to 1.12. A cache shared by all engines gains 3% at best: not taken. | in use on the training PC |
| [59](59-the-crash-on-a-busy-pc.md) | The crash on a busy PC | A mistake in Python before 3.13.4. It asks Windows for the machine type in a side thread and waits one second. On a busy PC that thread comes too late and reads memory that is gone. We no longer let Python ask. | repaired: `makhos/__init__.py` |

## Network and training

| Note | About | Answer | Status |
|---|---|---|---|
| [00](00-focused-training.md) | Exact endgames and middle-game starts | Built and trained for 10 iterations; the first approach was dropped soon after. | replaced by the search engine ([06](06-deep-search.md)) |
| [01](01-fast-selfplay.md) | Fast batched self-play | Yes, about 75 times as many games a minute (4,708 instead of 62). | done, belongs to the replaced first approach |
| [02](02-network.md) | Board-aware network | Better than the flat one, still far weaker than the engine. | replaced |
| [04](04-integration.md) | Train the new base model | Never finished: the search engine made it unnecessary. | dropped |
| [08](08-network-evaluation.md) | Network evaluation inside the deep search | Yes: 63.7% ± 3.1 at equal time in round 1. Rounds 1 to 5 gave `net_v1` to `net_v3`. | in use |
| [13](13-mid-late-game.md) | The mid-late game | An exact table for 5 pieces and games from chosen starts: `net_v4` and `net_v5`, both won twice. | in use |
| [17](17-output-signs.md) | Networks that could only raise the score | It could only raise scores. A paired start and three tries repaired it. 512 wide wins per position (55.7%) and draws at equal time (49.9%). | in use |
| [18](18-bigger-network-and-teacher.md) | A bigger network, a faster engine and a teacher | Yes: `net_v6` won 54.3% twice at equal time. Taught ones won only 51.7% and 50.4%. | in use: `net_v6`; the taught networks were rejected |
| [58](58-the-network-that-was-cut.md) | The network that was cut on its way into the engine | Not always. Writing a network for the engine cut its large weights: a little in `net_v7`, much in networks trained longer. Storing them with fewer places behind the point keeps them whole. | a repair is written and measured, but it is not in this version yet: `trimmed` still cuts |

## Endgame tables

| Note | About | Answer | Status |
|---|---|---|---|
| [19](19-small-endgame-table.md) | An endgame table small enough for a browser | 18.2 MB instead of 216 MB, nothing lost. 4.9 MB without distances misses very long wins. | in use on the web |
| [27](27-six-piece-table.md) | A perfect table for 6 pieces: ready to build | Yes, in well under an hour, checked on every 5-piece position. What it is worth is in [28](28-native-engine.md). | in use on the training PC (2.6 GB); too large for a browser |
| [29](29-compact-six-pieces.md) | Every 6-piece ending, small enough for a browser | Yes: 17.7 MB instead of 2.6 GB, all 2,426,085,676 positions compared, none wrong. On the way the search became 1.4 times as fast. | in use on the training PC, in test on the website |

## Trickster and beauty

| Note | About | Answer | Status |
|---|---|---|---|
| [03](03-styles.md) | Play styles | Styles choose among moves that a search says are close to the best. The first ones were too alike. | in use, livelier since [10](10-fun-styles.md) |
| [10](10-fun-styles.md) | More fun, same strength | Steering towards sacrifices, unusual moves, and เซ่น that cost next to nothing. Every allowed เซ่น cost 4.1 ± 1.4 points, so there is a limit. | in use |
| [12](12-umbrella-sacrifice.md) | ทิ้งร่ม for Trickster | A sacrifice that lets them capture into a king which we then take. Found by playing out the captures. | in use |
| [14](14-sacrifice-chains.md) | Sacrifices over several turns, forward and backward | Up to 7 sacrifices; 1,051 chains found forward and backward. | in use for the puzzles |
| [20](20-cool-search.md) | Searching for beauty instead of the win | Yes: 35% more beauty a game (5.71 instead of 4.23) and no fewer wins. | in use |
| [34](34-tricks-on-the-graphics-card.md) | Finding tricks on the graphics card | Yes: 3,650 ± 670 real ones per processor hour instead of 560 ± 220. The card is 2.5 times of that, asking the engine less is the rest. | a working tool, not used every day |
| [43](43-what-the-owner-finds-beautiful.md) | What the owner finds beautiful | Several pieces given one after another, no way out, then a big capture (สวยจัด). Quiet เซ่น only if their point is soon seen. | in use: the owner's taste is the measure for beauty |
| [44](44-groups-of-pieces.md) | Groups of pieces, as people see them | Yes: the corrected groups work on 99% of new boards. A building move brings a sound trick next turn 19.8% ± 1.4 of the time, another move 1.6% ± 0.4. | proven; building them brought nothing ([47](47-building-groups.md)) |
| [47](47-building-groups.md) | Does Trickster get more tricks if he builds groups of pieces? | No: the best of four settings gained 0.020 on the games it was chosen on and 0.002 ± 0.016 on new ones. | off (`groups=0`), finished |
| [52](52-real-sacrifices.md) | More real sacrifices? Not yet | No: 0.136 a game instead of 0.134 (+0.003 ± 0.052), and more than twice the time. | rejected; the code is not kept here |
| [53](53-why-real-tricks-are-rare.md) | Why real tricks are rare | Missing: 0.132 ± 0.028 a game are there and he plays 0.095 of them. Neither the opening nor his first move brings more. | explains why; nothing to switch on |

## Rival and levels

| Note | About | Answer | Status |
|---|---|---|---|
| [15](15-tempting-to-beat.md) | Tempting to beat | Yes: Rival gives back what it is ahead and ends in about even games. | in use in the local web page, never for rated games |

## Web app

| Note | About | Answer | Status |
|---|---|---|---|
| [11](11-release-and-web.md) | V0.2 documents, and a web app several people can use | Yes: one game per visitor, searches one at a time in a process of their own. | in use on a PC only; the public website is another page |
