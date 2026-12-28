# Networks of the first approach

The project began with a policy and value network that learned by self-play with Monte Carlo tree search
(see "The first approach" in [docs/model/training.md](../docs/model/training.md)). The engine and its small network took its place;
those weights are in `makhos/engine/weights/`, one file for every version since the first.

| File | Why it is kept |
|---|---|
| `makhos_iter_162.pt` | in use: tells Explorer and Risky which moves are usual; `distill` and `train` start from it |
| `makhos_res_1.pt`, `makhos_res_1_control.pt` | the board-aware network and its control, lab note 2 |

**Where they come from.** The first network of this series learned from games of strong players. `makhos_iter_162` was trained on from it by self-play, so it still carries
something of those games. `makhos_res_1` and its control learned from the engine, on boards from self-play of that series.
