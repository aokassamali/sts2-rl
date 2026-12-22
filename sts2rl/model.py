"""The network that reads an encoded fight."""
import torch
from torch import nn


class CombatTransformer(nn.Module):
    """Let the player, cards and enemies in each fight look at each other."""

    def __init__(self):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=2, enable_nested_tensor=False
        )

    def forward(self, player, cards, card_mask, enemies, enemy_mask):
        """Return [batch, 1 + cards + enemies, 64] and a mask of the real entries."""
        player = player.unsqueeze(1)                             # [batch, 1, 64]
        everything = torch.cat([player, cards, enemies], dim=1)

        # Masks must be joined in the same order as the vectors.
        player_mask = torch.ones(player.shape[0], 1, dtype=torch.bool,
                                 device=player.device)
        mask = torch.cat([player_mask, card_mask, enemy_mask], dim=1)

        # Our masks say True for real. PyTorch wants True for padding.
        out = self.transformer(everything, src_key_padding_mask=~mask)
        return out.masked_fill(~mask.unsqueeze(-1), 0), mask
