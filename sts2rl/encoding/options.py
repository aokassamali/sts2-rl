"""Turn each option (heal, a shop relic, an event choice) into one 64-number vector."""
import torch
from torch import nn


class OptionEncoder(nn.Module):
    """Borrow the relic and potion embeddings, so a relic for sale is the relic you'd hold."""

    def __init__(self, kind_count, relic_encoder, potion_encoder):
        super().__init__()
        self.kind = nn.Embedding(kind_count, 8, padding_idx=0)
        self.key = nn.Embedding(1024, 16, padding_idx=0)
        self.relic = relic_encoder.relic         # the same embedding, not a copy
        self.potion = potion_encoder.potion
        self.project = nn.Linear(8 + 16 + 32 + 32 + 1, 64)

    def forward(self, kinds, keys, relic_ids, potion_ids, prices):
        """Take five [batch, options] tensors. Return [batch, options, 64] and a mask."""
        prices = (prices / 100).unsqueeze(-1)            # [batch, options, 1]
        features = torch.cat([
            self.kind(kinds), self.key(keys),
            self.relic(relic_ids), self.potion(potion_ids), prices,
        ], dim=2)                                        # [batch, options, 89]
        # Every real option has a kind. The other four can be 0 for a real option.
        present = kinds != 0
        vectors = self.project(features)
        return vectors.masked_fill(~present.unsqueeze(-1), 0), present
