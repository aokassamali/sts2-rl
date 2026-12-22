"""Turn each potion held into its own 64-number vector."""
from torch import nn


class PotionEncoder(nn.Module):
    def __init__(self, potion_count):
        super().__init__()
        self.potion = nn.Embedding(potion_count, 32, padding_idx=0)
        self.project = nn.Linear(32, 64)

    def forward(self, potion_ids):
        """Take [batch, slots]. Return [batch, slots, 64] and a mask of the full slots."""
        ids = self.potion(potion_ids)                    # [batch, slots, 32]
        present = potion_ids != 0
        vectors = self.project(ids)
        return vectors.masked_fill(~present.unsqueeze(-1), 0), present
