"""Shared visual features and embeddings for both PyTorch methods."""

import math

import torch
from torch import Tensor, nn


def positions(length: int, width: int) -> Tensor:
    frequency = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
    phase = torch.arange(length)[:, None] * frequency
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(1)[None]


class TimeEmbedding(nn.Module):
    def __init__(self, width: int, time_dim: int):
        super().__init__()
        self.register_buffer(
            "freq",
            torch.exp(-math.log(10000.0) * torch.arange(time_dim // 2).float() / (time_dim // 2)),
        )
        self.mlp = nn.Sequential(nn.Linear(time_dim, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, steps: Tensor) -> Tensor:
        phase = steps.float()[:, None] * self.freq
        return self.mlp(torch.cat([phase.cos(), phase.sin()], dim=-1))


class ImageCNN(nn.Module):
    """Same two convolutions, NHWC flattening and projection as Flax."""

    def __init__(self, cfg):
        super().__init__()
        c = cfg.cnn
        a, b = c.channels
        k1, k2 = c.kernels
        p, q = c.padding
        self.conv = nn.Sequential(
            nn.Conv2d(c.input_channels, a, k1, padding=p),
            nn.BatchNorm2d(a),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(a, b, k2, padding=q),
            nn.BatchNorm2d(b),
            nn.ReLU(),
            nn.MaxPool2d(2) if c.second_pool else nn.Identity(),
        )
        self.mlp = nn.Linear(cfg.flat_dim, cfg.width)

    def forward(self, x):
        batch, n = x.shape[:2]
        y = self.conv(x.flatten(0, 1))
        return self.mlp(y.permute(0, 2, 3, 1).flatten(1)).reshape(batch, n, -1)
