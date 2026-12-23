"""Turn each room you could walk into next into one 64-number vector."""
import torch
from torch import nn


class RoomEncoder(nn.Module):
    """A room is its type plus the fewest and most rooms of each type after it."""

    def __init__(self, type_count, width=64):
        super().__init__()
        self.room_type = nn.Embedding(type_count + 1, width // 4, padding_idx=0)    # 0 means no room
        self.project = nn.Linear(width // 4 + type_count * 2, width)

    def forward(self, room_types, ahead):
        """Take [batch, rooms] and [batch, rooms, types, 2]. Return [batch, rooms, width] and a mask."""
        types = self.room_type(room_types)               # [batch, rooms, width // 4]
        ahead = ahead.flatten(2) / 5                     # [batch, rooms, types * 2]
        features = torch.cat([types, ahead], dim=2)
        present = room_types != 0
        vectors = self.project(features)
        return vectors.masked_fill(~present.unsqueeze(-1), 0), present
