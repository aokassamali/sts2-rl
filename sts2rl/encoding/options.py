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
        self.project = nn.Linear(8 + 16 + 32 + 32 + 4, 64)

    def forward(self, kinds, keys, relic_ids, potion_ids, prices, gold, hp, max_hp):
        """Take eight [batch, options] tensors. Return [batch, options, 64] and a mask."""
        # A price is a cost. The other three numbers are signed changes.
        amounts = torch.stack([prices / 100, gold / 100, hp / 10, max_hp / 10],
                              dim=2)                     # [batch, options, 4]
        features = torch.cat([
            self.kind(kinds), self.key(keys),
            self.relic(relic_ids), self.potion(potion_ids), amounts,
        ], dim=2)                                        # [batch, options, 92]
        # Every real option has a kind, even when all other inputs are 0.
        present = kinds != 0
        vectors = self.project(features)
        return vectors.masked_fill(~present.unsqueeze(-1), 0), present
