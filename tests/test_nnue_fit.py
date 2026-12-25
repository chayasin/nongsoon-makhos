import numpy as np

from makhos.learn import nnue


def test_fit_tries_several_starts_and_keeps_the_best(tmp_path, monkeypatch, capsys):
    rng, n = np.random.default_rng(0), 3000
    boards = rng.choice(np.array([0, 0, 0, 0, 0, 1, -1, 2, -2], np.int8), (n, 32))
    np.savez(tmp_path / '1.npz', boards=boards, scores=(boards.sum(1) * 50).astype(np.int16),
             results=np.sign(boards.sum(1)).astype(np.int8), games=np.arange(n) // 10)
    monkeypatch.setattr(nnue, 'GAMES', str(tmp_path))
    monkeypatch.setattr(nnue, 'NET', str(tmp_path / 'net.npz'))
    kept = []
    once = nnue._fit_once
    monkeypatch.setattr(nnue, '_fit_once', lambda *a: kept.append(once(*a)) or kept[-1])
    nnue.fit(hidden=16, epochs=2, batch=256, tries=2)
    assert len(kept) == 2 and not np.array_equal(kept[0][1]['w1'], kept[1][1]['w1'])
    best = min(kept, key=lambda k: k[0][2])[1]
    with np.load(tmp_path / 'net.npz') as saved:
        assert all(np.array_equal(saved[k], best[k]) for k in best)
    said = capsys.readouterr().out
    assert 'network in use' in said and 'start 1' in said
