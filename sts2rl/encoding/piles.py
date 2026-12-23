"""Learn one vector for each card pile."""
import torch
from torch import nn


class PileEncoder(nn.Module):
    """Turn each pile into one vector."""

    def __init__(self, width=64):
        super().__init__()
        self.mix = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        self.which = nn.Parameter(torch.randn(3, width))   # a label: draw, discard, exhaust

    def forward(self, cards, copies):
        """Take [batch, kinds, width] card vectors and [batch, 3, kinds] copies in each pile."""
        piles = copies @ cards                          # [batch, 3, width]
        return self.mix(piles / 10) + self.which
