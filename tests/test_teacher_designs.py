import pytest
import torch

from makhos.learn import teacher, teacher_designs as designs


@pytest.mark.parametrize('name', designs.DESIGNS)
def test_saved_and_loaded_it_says_the_same(name, tmp_path):
    torch.manual_seed(0)
    net = designs.DESIGNS[name]().eval()
    boards, base = torch.randint(-2, 3, (6, 32), dtype=torch.int8), torch.zeros(6)
    path = str(tmp_path / 't.pt')
    torch.save({'design': name, 'size': net.size, 'weights': net.state_dict()}, path)
    again = teacher.load(path, torch.device('cpu')).eval()
    with torch.no_grad():
        said = net(boards, base)
        assert said.shape == (6, 2) and torch.allclose(said, again(boards, base))
        moved = boards.clone()
        moved[:, 31] = torch.where(boards[:, 31] == 1, 0, 1)
        assert not torch.allclose(said, net(moved, base))  # it sees the last square


def test_no_two_squares_share_a_place():
    for net in (designs.Grid(8, 1, True), designs.Grid(8, 1, False)):
        assert len(set(net.place.tolist())) == 32


def test_the_lowest_loss_wins(tmp_path):
    log = tmp_path / 'log'
    log.write_text('square 96x8 1M: target loss 0.4100\nlooking 192x6 2M: target loss 0.4001\n')
    assert designs.winner(log) == 'looking 192x6'
