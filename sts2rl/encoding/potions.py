"""Turn each potion held into its own vector of width numbers (64 unless told otherwise)."""
from torch import nn


class PotionEncoder(nn.Module):
    def __init__(self, potion_count, width=64):
        super().__init__()
        self.potion = nn.Embedding(potion_count, width // 2, padding_idx=0)
        self.project = nn.Linear(width // 2, width)

    def forward(self, potion_ids):
        """Take [batch, slots]. Return [batch, slots, width] and a mask of the full slots."""
        ids = self.potion(potion_ids)                    # [batch, slots, width // 2]
        present = potion_ids != 0
        vectors = self.project(ids)
        return vectors.masked_fill(~present.unsqueeze(-1), 0), present
