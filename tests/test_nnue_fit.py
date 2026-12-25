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


def test_a_new_network_equals_the_table_and_can_lower_scores(monkeypatch):
    torch = __import__('torch')
    rng = np.random.default_rng(1)
    idx = torch.from_numpy(np.sort(rng.choice(128, (500, 16)), axis=1))
    base, target = torch.zeros(500), torch.full((500,), 0.9)  # every score should go up: the push that once made all weights positive
    rows = torch.arange(500)
    seen = {}

    def held_out(logits):
        seen['out'] = logits(rows)
        return 0.0, 0.0, 0.0

    monkeypatch.setattr(torch.optim.AdamW, 'step', lambda self, *a: None)
    _, net = nnue._fit_once(32, 1, 100, rows, idx, base, target, held_out, lambda *a: None)
    assert seen['out'].abs().max() < 1e-4 and (net['w3'] > 0).sum() == (net['w3'] < 0).sum() == 8
    monkeypatch.undo()
    _, net = nnue._fit_once(32, 20, 100, rows, idx, base, target, held_out, lambda *a: None)
    assert (net['w3'] < 0).any()
