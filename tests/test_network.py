"""Checks the board-aware network's shared interface and the checkpoint loader."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.loader import build_model, load_model, save_model
from models.net import MakhosNet
from models.resnet import MakhosResNet
from rl_env.makhos_env import MakhosEnv


def random_boards(count=16):
    return torch.from_numpy(np.random.default_rng(0).integers(-2, 3, (count, 32), dtype=np.int8))


def test_square_layout_matches_env():
    env, net = MakhosEnv(), MakhosResNet(8, 1)
    for i in range(32):
        r, c = env.idx_to_coord(i)
        assert net.cells[i] == r * 8 + c
        assert net.lookup[r * 8 + c] == i
    assert (net.lookup == 32).sum() == 32


def test_policy_index_is_source_times_32_plus_target():
    """Changing one square's source vector may only change that square's 32 logits."""
    net = MakhosResNet(8, 1).eval()
    before = net(random_boards(1))[0]
    source = net.source

    class Edited(torch.nn.Module):
        def forward(self, x):
            y = source(x).clone()
            y[:, 5] += 1
            return y

    net.source = Edited()
    changed = (net(random_boards(1))[0] != before)[0].nonzero()[:, 0]
    assert len(changed) and set((changed // 32).tolist()) == {5}


@pytest.mark.parametrize('arch,config', [('mlp', {}), ('mlp', {'hidden_dim': 64}),
                                         ('resnet', {'channels': 16, 'blocks': 2})])
def test_interface_and_round_trip(tmp_path, arch, config):
    model = build_model(arch, config).eval()
    x = random_boards()
    policy, value = model(x)
    assert policy.shape == (16, 1024) and value.shape == (16, 1)
    assert value.abs().max() <= 1
    torch.testing.assert_close(model(x.float())[0], policy)  # int8 and float input agree
    torch.testing.assert_close(model(x[:1])[0], policy[:1], atol=1e-4, rtol=1e-4)

    path = str(tmp_path / 'net.pt')
    save_model(model, path)
    loaded = load_model(path)
    assert not loaded.training and type(loaded) is type(model)
    torch.testing.assert_close(loaded(x)[0], policy)
    torch.testing.assert_close(loaded(x)[1], value)


def test_loads_old_bare_state_dict(tmp_path):
    model = MakhosNet().eval()
    path = str(tmp_path / 'old.pt')
    torch.save(model.state_dict(), path)
    torch.testing.assert_close(load_model(path)(random_boards())[0], model(random_boards())[0])


def test_loads_every_kind_of_file_in_models():
    root = os.path.join(os.path.dirname(__file__), '..', 'models')
    for name in ('makhos_iter_0.pt', 'makhos_iter_162.pt', 'makhos_cloned_master.pt', 'makhos_res_0.pt'):
        path = os.path.join(root, name)
        if os.path.exists(path):
            assert load_model(path)(random_boards())[1].shape == (16, 1)
