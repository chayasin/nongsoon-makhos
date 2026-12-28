import numpy as np
import torch

from makhos.learn import teacher


def test_teacher_sees_the_right_squares_and_starts_near_the_table():
    net = teacher.Teacher(16, 1)
    assert net.squares.tolist()[:5] == [1, 3, 5, 7, 8] and len(net.squares) == 32  # index = row * 4 + column // 2
    boards = torch.zeros(2, 32, dtype=torch.int8)
    boards[1, 4] = 2
    seen = {}
    net.first.register_forward_hook(lambda m, x, y: seen.update(x=x[0]))
    net(boards, torch.zeros(2))
    assert seen['x'][1, 1, 1, 0] == 1 and seen['x'][:, :4].sum() == 1  # one king of our own on row 1, column 0


def test_teacher_trains_saves_and_loads(tmp_path, monkeypatch, capsys):
    rng, n = np.random.default_rng(0), 3000
    boards = rng.choice(np.array([0, 0, 0, 0, 0, 1, -1, 2, -2], np.int8), (n, 32))
    np.savez(tmp_path / '1.npz', boards=boards, scores=(boards.sum(1) * 50).astype(np.int16),
             results=np.sign(boards.sum(1)).astype(np.int8), games=np.arange(n) // 10)
    monkeypatch.setattr(teacher, 'GAMES', str(tmp_path))
    monkeypatch.setattr(teacher.torch.cuda, 'is_available', lambda: False)
    out = str(tmp_path / 'teacher.pt')
    teacher.train(0.05, 16, 1, 256, 2e-3, out)
    assert 'all held-out games' in capsys.readouterr().out
    teacher.train(0.02, 99, 9, 256, 1e-3, str(tmp_path / 'next.pt'), start=out)  # its own size, not 99 x 9
    assert 'continuing' in capsys.readouterr().out and torch.load(tmp_path / 'next.pt', weights_only=True)['size'] == (16, 1)
    saved = torch.load(out, map_location='cpu', weights_only=True)
    teacher.Teacher(*saved['size']).load_state_dict(saved['weights'])


def test_small_network_learns_from_two_teachers(tmp_path, monkeypatch):
    from makhos.learn import nnue
    rng, n = np.random.default_rng(0), 2000
    boards = rng.choice(np.array([0, 0, 0, 0, 0, 1, -1, 2, -2], np.int8), (n, 32))
    np.savez(tmp_path / '1.npz', boards=boards, scores=np.zeros(n, np.int16), results=np.zeros(n, np.int8), games=np.arange(n) // 10)
    monkeypatch.setattr(nnue, 'GAMES', str(tmp_path))
    monkeypatch.setattr(teacher, 'answers', lambda path, b, base: torch.full((len(b),), {'a': 1.0, 'b': 0.0}[path], device=base.device))
    seen = []
    monkeypatch.setattr(nnue, '_fit_once', lambda *a: seen.append(a[6]) or ((0, 0, 0, [0] * 4), {'w3': np.ones(16)}))
    nnue.fit(hidden=16, tries=1, teacher=['a', 'b'], trust=0.75, mix=0.8, out=str(tmp_path / 'net.npz'))
    assert torch.allclose(seen[0].cpu(), torch.tensor(0.75 * 0.8 + 0.25 * 0.5))  # level boards without a winner: target 0.5
