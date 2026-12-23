"""Turn what is being decided right now into one 64-number vector."""
import torch
from torch import nn


class SituationEncoder(nn.Module):
    """The choice, event, act boss and what asked for a card, ready to add to the player."""

    def __init__(self, choice_count, event_count, boss_count, option_encoder, relic_encoder):
        """Each count includes row 0, which means none."""
        super().__init__()
        self.choice = nn.Embedding(choice_count, 64, padding_idx=0)
        self.event = nn.Embedding(event_count, 64, padding_idx=0)
        self.boss = nn.Embedding(boss_count, 64, padding_idx=0)
        self.key = option_encoder.key
        self.relic = relic_encoder.relic
        self.project = nn.Linear(16 + 32, 64, bias=False)

    def forward(self, choice, event, boss, asked_key, asked_relic):
        """Take five [batch] tensors of IDs. Return [batch, 64]."""
        # Two empty rows and no bias add exactly zero when nothing asked.
        asked = torch.cat([self.key(asked_key), self.relic(asked_relic)], dim=1)  # [batch, 48]
        return self.choice(choice) + self.event(event) + self.boss(boss) + self.project(asked)
