"""Turn each room you could walk into next into one 64-number vector."""
import torch
from torch import nn


class RoomEncoder(nn.Module):
    """A room is its type plus the fewest and most rooms of each type after it."""

    def __init__(self, type_count):
        super().__init__()
        # Not self.type: every module already has a method with that name.
        self.room_type = nn.Embedding(type_count + 1, 16, padding_idx=0)    # 0 means no room
        self.project = nn.Linear(16 + type_count * 2, 64)

    def forward(self, room_types, ahead):
        """Take [batch, rooms] and [batch, rooms, types, 2]. Return [batch, rooms, 64] and a mask."""
        types = self.room_type(room_types)               # [batch, rooms, 16]
        ahead = ahead.flatten(2) / 5                     # [batch, rooms, types * 2]
        features = torch.cat([types, ahead], dim=2)
        present = room_types != 0
        vectors = self.project(features)
        return vectors.masked_fill(~present.unsqueeze(-1), 0), present
