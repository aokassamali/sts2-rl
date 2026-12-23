"""Turn what is being decided right now into one 64-number vector."""
import torch
from torch import nn


class SituationEncoder(nn.Module):
    """The choice, event, act boss and what asked for a card, ready to add to the player."""

    def __init__(self, choice_count, event_count, boss_count, option_encoder, relic_encoder, width=64):
        """Each count includes row 0, which means none."""
        super().__init__()
        self.choice = nn.Embedding(choice_count, width, padding_idx=0)
        self.event = nn.Embedding(event_count, width, padding_idx=0)
        self.boss = nn.Embedding(boss_count, width, padding_idx=0)
        self.key = option_encoder.key
        self.relic = relic_encoder.relic
        self.project = nn.Linear(width // 4 + width // 2, width, bias=False)

    def forward(self, choice, event, boss, asked_key, asked_relic):
        """Take five [batch] tensors of IDs. Return [batch, width]."""
        asked = torch.cat([self.key(asked_key), self.relic(asked_relic)], dim=1)  # [batch, 48 at width 64]
        return self.choice(choice) + self.event(event) + self.boss(boss) + self.project(asked)
