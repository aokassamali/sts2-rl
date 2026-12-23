"""Turn the player's numbers and powers into one 64-number vector."""
import math

import torch
from torch import nn


def calculate_incoming_damage(enemies):
    """Sum displayed enemy attacks before player block."""
    total_damage = 0
    for enemy in enemies:
        for intent in enemy.get("intents") or []:
            # A reported total already includes all hits.
            if "total_damage" in intent:
                total_damage += intent["total_damage"]
            elif "damage" in intent:
                total_damage += intent["damage"] * intent.get("hits", 1)
    return total_damage


def player_features(hp, max_hp, block, energy, max_energy, gold,
                    combat_round, ascension, act, floor, incoming_damage):
    """Return 12 scaled values in a fixed order for the player encoder."""
    # Estimate HP from the displayed attacks and current block only.
    unblocked_damage = max(0, incoming_damage - block)
    projected_hp = max(0, hp - unblocked_damage)

    return [
        hp / 100,
        max_hp / 100,
        block / 100,
        incoming_damage / 100,
        projected_hp / 100,
        energy / 3,
        max_energy / 3,
        math.log1p(gold) / math.log1p(100),
        combat_round / 10,
        ascension / 10,
        act / 3,
        floor / 50,
    ]


class PlayerEncoder(nn.Module):
    """Encode the player with the same PowerEncoder the enemies use."""

    def __init__(self, power_encoder, width=64):
        super().__init__()
        self.power_encoder = power_encoder
        self.project = nn.Linear(12 + width // 4, width)

    def forward(self, player_stats, power_ids, power_amounts):
        # The player counts as one creature, so power inputs are [batch, 1, powers].
        powers = self.power_encoder(power_ids, power_amounts)  # [batch, 1, width // 4]
        powers = powers.squeeze(1)                             # [batch, width // 4]
        features = torch.cat([player_stats, powers], dim=-1)   # [batch, 12 + width // 4]
        return self.project(features)                          # [batch, width]
