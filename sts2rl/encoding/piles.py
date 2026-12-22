"""Learn one vector for each card pile."""
import torch
from torch import nn


class PileEncoder(nn.Module):
    """Turn each pile into one vector."""

    def __init__(self):
        super().__init__()
        self.mix = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))
        self.which = nn.Parameter(torch.randn(3, 64))   # a label: draw, discard, exhaust

    def forward(self, cards, copies):
        """Take [batch, kinds, 64] card vectors and [batch, 3, kinds] copies in each pile."""
        piles = copies @ cards                          # [batch, 3, 64]
        return self.mix(piles / 10) + self.which
