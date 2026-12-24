"""
Load and save any project network.

New checkpoints are {'arch', 'config', 'state_dict'}. Older files are a bare MakhosNet state dict.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.net import MakhosNet
from models.resnet import MakhosResNet

ARCHS = {'mlp': MakhosNet, 'resnet': MakhosResNet}


def describe(model):
    """Return (arch, config), enough to build an identical empty network."""
    if isinstance(model, MakhosResNet):
        return 'resnet', dict(model.config)
    if isinstance(model, MakhosNet):
        return 'mlp', {'hidden_dim': model.fc1.out_features}
    raise TypeError(f"unknown network type {type(model).__name__}")


def build_model(arch, config=None):
    return ARCHS[arch](**(config or {}))


def to_checkpoint(model):
    """Self-describing CPU checkpoint; also safe to send to worker processes."""
    arch, config = describe(model)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return {'arch': arch, 'config': config, 'state_dict': state}


def from_checkpoint(data, device='cpu'):
    """Build the network, in evaluation mode, from a new checkpoint or an old bare state dict."""
    if 'state_dict' not in data:
        data = {'arch': 'mlp', 'config': {'hidden_dim': data['fc1.weight'].shape[0]}, 'state_dict': data}
    model = build_model(data['arch'], data['config'])
    model.load_state_dict(data['state_dict'])
    return model.to(device).eval()


def load_model(path, device='cpu'):
    return from_checkpoint(torch.load(path, map_location='cpu', weights_only=True), device)


def save_model(model, path):
    """Write through a temporary file so readers never see a partial checkpoint."""
    tmp = f"{path}.tmp"
    torch.save(to_checkpoint(model), tmp)
    os.replace(tmp, path)
