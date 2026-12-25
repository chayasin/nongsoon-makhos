"""makhos/play/styles.py: everything test_styles.py asks of makhos/play/styles.py, plus flair by situation and steering."""
import os
import numpy as np
import pytest

from makhos.engine.alphabeta import DECIDED, WIN
from makhos.engine.rules import P1
from makhos.play import styles as new
from makhos.play.board import moves, to_vector
from tests import test_styles as old
from tests.test_styles import (engine, needs_table, position, test_capture_paths_with_the_same_action,  # noqa: F401
                               test_explorer_plays_sound_unusual_moves, test_only_annoying_gives_a_man_for_a_little_less,
                               test_openings_vary_without_losing_strength, test_shot_is_played,
                               test_trickster_throws_in_a_king_only_when_the_win_stays_proven,
                               test_unsound_sacrifices_are_refused, test_very_few_nodes_still_give_a_real_score,
                               test_won_endgames_are_won_as_fast_as_possible)


@pytest.fixture(autouse=True)
def use_new_styles(monkeypatch):
    for name in ('STYLES', 'choose', 'get_style', 'win_chance'):
        monkeypatch.setattr(old, name, getattr(new, name))


def test_same_interface():
    from makhos.measure import styles_v1 as styles
    public = {n for n in vars(styles) if not n.startswith('_')}
    assert public <= set(vars(new)) and set(styles.STYLES) <= set(new.STYLES)


def test_flair_grows_with_the_lead():
    style = new.get_style('trickster')
    assert not new._allowed(-20, 0, style)  # level: 12% is too much
    assert new._allowed(20, 120, style)  # clearly ahead: 33% is fine
    assert not new._allowed(-20, 120, style)  # but the lead may not be thrown away
    assert not new._allowed(-80, -60, style)  # behind
    assert not new._allowed(100, WIN - 9, style)  # a proven win stays proven
    drops = [new._max_drop(style, c) for c in np.linspace(0, 1, 21)]
    assert drops == sorted(drops) and (drops[0], drops[-1]) == (style.level_drop, style.max_drop)
    assert new._max_drop(new.get_style('trickster', max_drop=0.0), 0.5) == 0


# (2,3)-(1,4) is taken by (0,3), which lands on (2,5); then two pieces, one a king, come back in one move
SHOT_FOR_TWO = """
...x....
........
...o.x.x
....x...
........
....o...
.....o.o
..o.X..."""


@needs_table
@pytest.mark.parametrize('swap', [False, True])
def test_only_trickster_calls_it_a_shot(engine, swap):  # noqa: F811
    state = old.flipped(position(SHOT_FOR_TWO)) if swap else position(SHOT_FOR_TWO)
    d = new.choose(state, 'trickster', engine, 20000)
    assert (d.reason, d.action) == ('shot', old.act((2, 3), (1, 4)))
    assert not d.sacrifice.beautiful  # one man goes down
    assert new.choose(state, 'annoying', engine, 20000).reason == 'combination'
    assert new.choose(state, 'master', engine, 20000).reason == 'strongest'


def test_forced_wins_stay_well_short_of_the_draw():
    style = new.get_style('trickster')
    assert new._allowed(WIN - 48, WIN - 9, style) and not new._allowed(WIN - 49, WIN - 9, style)


# live game: (7,2)-(6,1) is taken by (5,2), which becomes a king on (7,0); a second offer pulls it out and we take it
ROM = """
.x.x....
....x...
.......x
........
...o.o..
..x.....
.....o..
..o.o..."""


@needs_table
@pytest.mark.parametrize('swap', [False, True])
def test_trickster_plays_a_sound_rom(engine, swap):  # noqa: F811
    state = old.flipped(position(ROM)) if swap else position(ROM)
    d = new.choose(state, 'trickster', engine, 50000)
    assert (d.reason, d.action) == ('umbrella', old.act((7, 2), (6, 1)))


def test_ranking():
    from makhos.play.sacrifice import Line, Sacrifice
    from makhos.play.umbrella import Rom, Umbrella
    two_men, king = Sacrifice('sacrifice', Line(2, deepest=2)), Sacrifice('sacrifice', Line(0, 1, deepest=1, king_down=True))
    small, large, rom = Umbrella(1, 2, 1, False), Umbrella(1, 3, 2, True), Rom(1, 1, 0)
    assert (new._size(two_men) < new._size(None, None, small) < new._size(king) < new._size(None, None, large)
            < new._size(None, rom))
    assert new._big({0: two_men, 1: king}, {3: rom}, {1: small, 2: large}) == [0, 1, 2, 3]


def test_steering_limits():
    style = new.get_style('trickster')
    assert new._may_steer(-5, 0, style) and not new._may_steer(-20, 0, style)
    assert not new._may_steer(-120, -100, style)
    assert new._may_steer(180, 200, style)
    assert not new._may_steer(200, WIN - 9, style) and not new._may_steer(-WIN + 9, -200, style)


@needs_table
def test_prospect_sees_the_shot_coming(engine, monkeypatch):  # noqa: F811
    # (4,1)-(5,0) is a mistake that gives the position in SHOT
    before = to_vector(position(old.SHOT.replace('.....o..\nx...o...', '.x...o..\n....o...')).board, P1)
    style = new.get_style('trickster')
    careful = new._prospect(engine, style, before)
    monkeypatch.setattr(new, 'REPLY_SCALE', 1000)  # an opponent who hardly tells good answers from bad ones
    careless = new._prospect(engine, style, before)
    assert careful < 0.1 < careless


class Prospects:
    """Engine stand-in: every move is worth the same."""
    def reset(self):
        pass

    def search(self, board, **_):
        return int(moves(board)[1][0]), 0, 5, 1

    def analyse(self, board, **_):
        acts = moves(board)[1]
        return acts, np.zeros(len(acts), np.int64), 5, 1


def test_trickster_steers_to_the_better_prospect(monkeypatch):
    from makhos.engine.rules import MakhosState
    state = MakhosState()
    target = moves(to_vector(state.board, P1))[0][2]
    monkeypatch.setattr(new, '_prospect', lambda e, s, out, *_: 0.5 * np.array_equal(out, target))
    monkeypatch.setattr(new.cool, 'expected', lambda e, outs, turns: np.array([3.0 * np.array_equal(out, target) for out in outs]))
    for style in ('trickster', new.get_style('trickster', cool=0)):  # for beauty, and the older way that Risky uses
        d = new.choose(state, style, Prospects())
        assert d.reason == 'steering' and np.array_equal(to_vector(d.state.board, P1), target)
    assert new.choose(state, new.get_style('trickster', steer=0, variety=0), Prospects()).reason == 'strongest'
    assert new.choose(state, 'trickster', Prospects(), nodes=new.STEER_MIN_NODES - 1).reason != 'steering'
    assert new.choose(state, 'master', Prospects()).reason != 'steering'
    assert abs(d.score) <= DECIDED


@needs_table
def test_exact_endgames_stay_exact_but_get_fun(engine):  # noqa: F811
    from makhos.engine import tablebase as tb
    table, rng, shows, traps, losing, plain, drawn = tb.load(), np.random.default_rng(5), 0, 0, 0.0, 0.0, 0
    for _ in range(400):
        vec = np.zeros(32, np.int8)
        vec[rng.choice(np.arange(4, 28), 4, replace=False)] = rng.choice([1, 1, 2, -1, -1, -2], 4)
        value = tb.probe(table, vec)
        if value not in (0, 1) or len(moves(vec)[0]) < 2:
            continue
        state = position('\n'.join(['........'] * 8))
        for i, p in enumerate(vec):
            state.board[i // 4][i % 4 * 2 + (i // 4 % 2 == 0)] = int(p)
        d = new.choose(state, 'trickster', engine, 2000)
        after = to_vector(d.state.board, P1)
        assert -np.sign(tb.child_value(table, after)) == value  # never gives a win or a draw away
        shows += d.reason in ('umbrella', 'shot', 'sacrifice', 'combination')
        if value == 0 and d.reason == 'trap':
            traps += 1
            drawn += 1
            options = [o for o in moves(vec)[0] if tb.child_value(table, o) == 0]
            losing += new._trap(table, after)
            plain += np.mean([new._trap(table, o) for o in options])
    assert shows >= 3 and traps >= 10 and losing > plain
    print(f"{shows} shows, {traps} traps: losing answers {losing / drawn:.0%} against {plain / drawn:.0%} for a random drawing move")


def test_risky_dares_more_than_trickster_but_keeps_proven_wins():
    risky, trickster = new.get_style('risky'), new.get_style('trickster')
    level = 0
    assert new._allowed(level - 30, level, risky) and not new._allowed(level - 30, level, trickster)
    assert not new._allowed(level - 200, level, risky)  # not just throwing pieces away
    assert not new._allowed(100, WIN - 9, risky) and not new._allowed(-WIN + 5, level, risky)


def test_risky_plays_strange_moves_when_there_is_no_trick(engine):  # noqa: F811
    from makhos.engine.rules import MakhosState
    start = MakhosState()
    _, acts = moves(to_vector(start.board, P1))

    def usual(_):
        logits = np.full(1024, -9.0)
        logits[acts[0]] = 5.0  # only the first move is usual
        return logits
    d = new.choose(start, 'risky', engine, 20000, usual)
    assert d.reason == 'unusual' and d.action != acts[0]
    assert new.choose(start, 'trickster', engine, 20000, usual).reason != 'unusual'


def test_rival_gives_a_lead_back_but_plays_for_real_when_behind(engine):  # noqa: F811
    state = position("...x.... ..x...x. .x.....x o...o... ...o...x ..o.x... ........ ....o.o.")
    best = new.choose(state, 'master', engine, 50000)
    d = new.choose(state, 'rival', engine, 50000)
    assert best.score > new.RIVAL_SLACK and d.score >= -new.RIVAL_SLACK and (d.reason != 'tempting' or d.score < best.score)
    hopeful = new.get_style('rival', target=10 ** 6)  # never far enough ahead: always the best move
    assert new.choose(state, hopeful, engine, 50000).action == best.action


def test_dodged_trap_from_a_live_game(engine):  # noqa: F811
    import json
    from makhos.engine.rules import MakhosState
    with open(os.path.join(os.path.dirname(__file__), 'dodged_trap.json')) as f:
        lines = json.load(f)
    before = MakhosState()
    for m in lines['moves']:
        before.make_move([tuple(q) for q in m])
    right, wrong = before.clone(), before.clone()
    right.make_move([tuple(q) for q in lines['right']])
    wrong.make_move([tuple(q) for q in lines['wrong']])
    assert new.dodged(engine, before, right) and not new.dodged(engine, before, wrong)


def test_danger_is_low_at_the_start_and_leaves_exact_endgames_alone(engine):  # noqa: F811
    from makhos.engine.rules import MakhosState
    hard, trick = new.danger(engine, MakhosState())
    assert 0 <= hard < 0.1 and 0 <= trick < 0.1
    assert new.danger(engine, position("........ ........ .x...... ........ ........ ..o..... ........ ....o...")) == (0.0, 0.0)
