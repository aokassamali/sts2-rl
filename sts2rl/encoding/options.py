"""Turn each option (heal, a shop relic, an event choice) into one 64-number vector."""
import torch
from torch import nn


class OptionEncoder(nn.Module):
    """Borrow the relic and potion embeddings, so a relic for sale is the relic you'd hold."""

    def __init__(self, kind_count, relic_encoder, potion_encoder, width=64):
        super().__init__()
        half, quarter, eighth = width // 2, width // 4, width // 8
        self.kind = nn.Embedding(kind_count, eighth, padding_idx=0)
        self.key = nn.Embedding(1024, quarter, padding_idx=0)
        self.relic = relic_encoder.relic
        self.potion = potion_encoder.potion
        self.project = nn.Linear(eighth + quarter + half + half + 4, width)

    def forward(self, kinds, keys, relic_ids, potion_ids, prices, gold, hp, max_hp):
        """Take eight [batch, options] tensors. Return [batch, options, width] and a mask."""
        # A price is a cost. The other three numbers are signed changes.
        amounts = torch.stack([prices / 100, gold / 100, hp / 10, max_hp / 10],
                              dim=2)                     # [batch, options, 4]
        features = torch.cat([
            self.kind(kinds), self.key(keys),
            self.relic(relic_ids), self.potion(potion_ids), amounts,
        ], dim=2)                                        # [batch, options, 92 at width 64]
        present = kinds != 0
        vectors = self.project(features)
        return vectors.masked_fill(~present.unsqueeze(-1), 0), present
