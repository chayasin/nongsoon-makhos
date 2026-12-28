import os
import shutil

import numpy as np
import pytest

from makhos.engine import tablebase as tb
from makhos.engine.alphabeta import BEST_NET, AlphaBeta
from makhos.learn import fast

pytestmark = pytest.mark.skipif(not (shutil.which('node') and os.path.exists(fast.TABLE)), reason='needs node and the small endgame table')


@pytest.fixture(scope='module')
def played(tmp_path_factory):
    folder = tmp_path_factory.mktemp('games')
    fast.data(BEST_NET, 3000, 2, 0.06, out=str(folder), seed=5)
    return [np.load(f) for f in sorted(folder.glob('*.npz'))]


def test_only_quiet_positions_with_a_choice(played):
    outs, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    assert len(played) == 2 and all(len(d['boards']) > 100 for d in played)
    for b in played[0]['boards'][:300]:
        assert tb.generate(b, outs, acts) > 1
        assert np.count_nonzero(outs[0]) == np.count_nonzero(b) > tb.MAX_PIECES


def test_scores_are_those_of_the_python_engine(played):
    engine, d = AlphaBeta(), played[0]
    rows = np.linspace(0, len(d['boards']) - 1, 60).astype(int)
    ours = []
    for i in rows:
        engine.reset()
        ours.append(engine.search(d['boards'][i], 3000)[1])
    a, b = (1 / (1 + np.exp(-np.clip(s, -900, 900) / 45)) for s in (np.array(ours, float), d['scores'][rows].astype(float)))
    assert np.corrcoef(a, b)[0, 1] > 0.95  # not equal: in a game the search remembers earlier moves


def test_results_agree_with_scores_that_are_proven(played):
    d = played[1]
    proven = np.abs(d['scores']) >= 15000
    assert (np.sign(d['scores'][proven]) == d['results'][proven]).mean() > 0.85  # 5% random moves can spoil a win


def test_a_network_is_as_strong_as_itself():
    s = fast.match(BEST_NET, BEST_NET, 500, 2, 40, seed=3).reshape(-1, 2)
    assert (s.sum(1) == 1).all()  # the same start twice, sides exchanged, no chance involved


def test_sums_that_could_overflow_are_trimmed():
    rng = np.random.default_rng(1)
    w1, b1 = rng.integers(-900, 900, (128, 3)), np.array([300, 300, 300])
    w1[:, 1] = -3000  # 16 pieces would reach -47,700
    new = fast.trimmed(w1, b1)
    assert all((fast.furthest(new, b1, sign) < 2 ** 15).all() for sign in (1, -1))
    assert (new[:, [0, 2]] == w1[:, [0, 2]]).all() and (new[:, 1] < -1900).all()


def test_speeds_and_a_match_with_different_nodes():
    mine, theirs = fast.speeds(BEST_NET, BEST_NET, 1)
    assert 0.6 < mine / theirs < 1.6
    assert len(fast.match(BEST_NET, BEST_NET, [300, 1500], 1, 2)) == 4


def test_move_depth_and_place_are_kept(played):
    outs, acts = np.zeros((tb.MAX_MOVES, 32), np.int8), np.zeros(tb.MAX_MOVES, np.int64)
    d = played[0]
    for b, move in zip(d['boards'][:200], d['move']):
        assert move in acts[:tb.generate(b, outs, acts)]
    assert (d['depth'] > 0).all() and (d['nodes'] > 0).all() and (np.diff(d['place'].astype(int))[np.diff(d['games']) == 0] > 0).all()


def test_a_match_that_saves_its_positions_is_the_same_match(tmp_path):
    plain, saved = (fast.match(BEST_NET, BEST_NET, [400, 900], 2, 20, seed=8, **more) for more in ({}, dict(save=str(tmp_path), special=(False, True))))
    assert (plain == saved).all()
    d = [np.load(f) for f in sorted(tmp_path.glob('*.npz'))]
    assert len(d) == 2 and all(set(x['by']) == {0, 1} and (x['by_special'] == (x['by'] == 1)).all() and len(x['nets']) == 2 for x in d)
    assert all((x['nodes'][x['by'] == 0] <= 400).all() and x['nodes'].max() > 400 for x in d)
