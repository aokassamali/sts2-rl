"""Turn each relic held into its own 64-number vector."""
import torch
from torch import nn


class RelicEncoder(nn.Module):
    """Relics are never added together: "9 of 10 attacks" must stay next to the attack."""

    def __init__(self, relic_count):
        super().__init__()
        self.relic = nn.Embedding(relic_count, 32, padding_idx=0)
        self.project = nn.Linear(32 + 1, 64)

    def forward(self, relic_ids, counters):
        """Take two [batch, relics] tensors. Return [batch, relics, 64] and a mask of real relics."""
        ids = self.relic(relic_ids)                      # [batch, relics, 32]
        counters = (counters / 10).unsqueeze(-1)         # [batch, relics, 1]
        features = torch.cat([ids, counters], dim=2)     # [batch, relics, 33]
        present = relic_ids != 0
        vectors = self.project(features)
        # The bias in project gives empty slots nonzero numbers, so clear them.
        return vectors.masked_fill(~present.unsqueeze(-1), 0), present
