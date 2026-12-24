"""Board-aware residual network. Same input and output format as MakhosNet."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(x + self.bn2(self.conv2(y)))


class MakhosResNet(nn.Module):
    """
    The 32 playable squares are placed on the real 8x8 board, one plane per piece type.
    A move's logit is the match between a vector for its source square and one for its target.
    """

    def __init__(self, channels=64, blocks=5, policy_dim=32, value_dim=64):
        super().__init__()
        self.config = dict(channels=channels, blocks=blocks, policy_dim=policy_dim, value_dim=value_dim)

        # square i sits at row i // 4; same layout as MakhosEnv.idx_to_coord
        cells = torch.tensor([i // 4 * 8 + i % 4 * 2 + (1 if i // 4 % 2 == 0 else 0) for i in range(32)])
        lookup = torch.full((64,), 32)  # unplayable cells read the extra empty 33rd square
        lookup[cells] = torch.arange(32)
        playable = torch.zeros(64)
        playable[cells] = 1
        rows = torch.arange(8.).repeat_interleave(8) / 7
        self.register_buffer('cells', cells, persistent=False)
        self.register_buffer('lookup', lookup, persistent=False)
        self.register_buffer('pieces', torch.tensor([1., 2., -1., -2.]).view(1, 4, 1), persistent=False)
        self.register_buffer('fixed', torch.stack([playable, rows]).view(1, 2, 8, 8), persistent=False)

        self.stem = nn.Conv2d(6, channels, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)
        self.blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])

        self.source = nn.Linear(channels, policy_dim)
        self.target = nn.Linear(channels, policy_dim)
        self.move_bias = nn.Parameter(torch.zeros(1024))

        self.value_squares = nn.Linear(channels, 8)
        self.value_fc = nn.Linear(8 * 32 + channels, value_dim)
        self.value_head = nn.Linear(value_dim, 1)

    def forward(self, x):
        # x shape: (batch_size, 32)
        planes = (x.float().unsqueeze(1) == self.pieces).to(self.fixed.dtype)
        planes = F.pad(planes, (0, 1))[:, :, self.lookup].view(-1, 4, 8, 8)
        h = torch.cat([planes, self.fixed.expand(len(x), -1, -1, -1)], 1)
        h = self.blocks(F.relu(self.stem_bn(self.stem(h))))
        squares = h.flatten(2)[:, :, self.cells].transpose(1, 2)  # (B, 32, channels)

        source, target = self.source(squares), self.target(squares)
        policy_logits = torch.bmm(source, target.transpose(1, 2)).flatten(1) + self.move_bias

        v = torch.cat([F.relu(self.value_squares(squares)).flatten(1), squares.mean(1)], 1)
        value = torch.tanh(self.value_head(F.relu(self.value_fc(v))))
        return policy_logits, value
