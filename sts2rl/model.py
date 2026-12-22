"""The network that reads an encoded fight."""
import torch
from torch import nn

from sts2rl.encoding.cards import CardEncoder
from sts2rl.encoding.enemies import EnemyEncoder
from sts2rl.encoding.piles import PileEncoder
from sts2rl.encoding.player import PlayerEncoder


class CombatTransformer(nn.Module):
    """Let everything the network can see look at everything else."""

    def __init__(self):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=2, enable_nested_tensor=False
        )

    def forward(self, player, cards, card_mask, enemies, enemy_mask, piles,
                potions, potion_mask, rooms, room_mask,
                options, option_mask, relics, relic_mask):
        """Return one vector per thing, [batch, things, 64], and a mask of the real ones.

        Moves find things by position, so this order must match the server's. In a full
        run: player 0, cards 1, enemies 33, piles 39, potions 42, rooms 50, options 57,
        relics 73, and 97 things in total.
        """
        player = player.unsqueeze(1)                             # [batch, 1, 64]
        everything = torch.cat([player, cards, enemies, piles,
                                potions, rooms, options, relics], dim=1)

        # Masks have one True or False per thing, joined in the same order.
        player_mask = torch.ones(player.shape[0], 1, dtype=torch.bool,
                                 device=player.device)
        # An empty pile is still real: it says a reshuffle is coming.
        pile_mask = torch.ones(piles.shape[0], 3, dtype=torch.bool, device=piles.device)
        mask = torch.cat([player_mask, card_mask, enemy_mask, pile_mask,
                          potion_mask, room_mask, option_mask, relic_mask], dim=1)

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


class CombatNet(nn.Module):
    """The whole network: encoders, transformer, move scorer and value head."""

    def __init__(self, card_vocab, enemy_vocab):
        super().__init__()
        self.cards = CardEncoder(card_vocab)
        self.enemies = EnemyEncoder(enemy_vocab)
        self.player = PlayerEncoder(self.enemies.power_encoder)
        self.piles = PileEncoder()
        self.transformer = CombatTransformer()
        self.scorer = MoveScorer()
        self.value = ValueHead()
        # Some cards ask you to pick another card. These vectors tell the network that is
        # happening: which card asked, and which cards are offered or already picked.
        self.asked_by = nn.Embedding(len(card_vocab["card"]), 64)
        self.zone = nn.Embedding(3, 64, padding_idx=0)
        self.picked = nn.Parameter(torch.randn(64))

    def forward(self, obs):
        """Take an observation from FightSim. Return [batch, moves] scores and [batch] guesses."""
        cards, card_mask = self.cards(*obs.cards)
        enemies, enemy_mask = self.enemies(**obs.enemies)
        player = self.player(*obs.player)
        player = player + obs.choosing.unsqueeze(1) * self.asked_by(obs.source)
        cards = cards + self.zone(obs.zone) + obs.picked.unsqueeze(2) * self.picked
        pile_cards, _ = self.cards(*obs.piles)
        piles = self.piles(pile_cards, obs.copies)
        # A single fight has no potions, rooms, options or relics to show.
        nothing = (cards[:, :0], card_mask[:, :0]) * 4
        out, _ = self.transformer(player, cards, card_mask, enemies, enemy_mask, piles, *nothing)
        return self.scorer(out, *obs.moves), self.value(out)
