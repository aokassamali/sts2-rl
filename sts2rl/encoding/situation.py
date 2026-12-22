"""Turn what is being decided right now into one 64-number vector."""
from torch import nn


class SituationEncoder(nn.Module):
    """The kind of choice, the open event and the act boss, ready to add to the player."""

    def __init__(self, choice_count, event_count, boss_count):
        """Each count includes row 0, which means none."""
        super().__init__()
        self.choice = nn.Embedding(choice_count, 64, padding_idx=0)
        self.event = nn.Embedding(event_count, 64, padding_idx=0)
        self.boss = nn.Embedding(boss_count, 64, padding_idx=0)

    def forward(self, choice, event, boss):
        """Take three [batch] tensors of IDs. Return [batch, 64]."""
        # No mask: this joins the player, which is always there. With no event open,
        # row 0 is all zeros and adds nothing.
        return self.choice(choice) + self.event(event) + self.boss(boss)
