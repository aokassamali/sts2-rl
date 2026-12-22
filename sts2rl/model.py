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


class MoveScorer(nn.Module):
    """Give every legal move one score from its card and its target."""

    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(64 + 64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, out, card_pos, target_pos, move_mask):
        """Return [batch, moves] scores. Positions index the transformer's vectors.

        Position 0 is the player. It stands in for a missing card or target, so
        End turn is (0, 0) and Defend is (its card, 0).
        """
        fights = torch.arange(out.shape[0], device=out.device).unsqueeze(1)
        cards = out[fights, card_pos]                    # [batch, moves, 64]
        targets = out[fights, target_pos]                # [batch, moves, 64]

        pair = torch.cat([cards, targets], dim=2)        # [batch, moves, 128]
        scores = self.score(pair).squeeze(-1)            # [batch, moves]
        # Softmax gives minus infinity a chance of exactly 0. Any other number leaks.
        return scores.masked_fill(~move_mask, float("-inf"))


class ValueHead(nn.Module):
    """Guess how well each fight will go from here."""

    def __init__(self):
        super().__init__()
        self.value = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, out):
        """Take the transformer's [batch, things, 64] and return [batch] guesses."""
        # The player is the one slot that is never padding.
        player = out[:, 0]                       # [batch, 64]
        return self.value(player).squeeze(-1)    # [batch]
