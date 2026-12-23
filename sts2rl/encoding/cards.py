"""Convert CLI hands to numbers, then learn one vector per card."""

import torch
from torch import nn

from sts2rl.encoding.vocab import encode_cards


def encode_hands(hands, vocab):
    """Pad hands on the right. Keep each hand in the order the CLI sent it."""
    width = max(len(hand) for hand in hands)
    effects = max((len(c.get("stats") or {}) for h in hands for c in h), default=0)
    shape = (len(hands), width)
    card_ids = torch.zeros(shape, dtype=torch.long)
    types = torch.zeros_like(card_ids)
    targets = torch.zeros_like(card_ids)
    numbers = torch.zeros(*shape, 3)
    effect_ids = torch.zeros(*shape, effects, dtype=torch.long)
    amounts = torch.zeros_like(effect_ids, dtype=torch.float32)

    for row, hand in enumerate(hands):
        ids = encode_cards([c["id"] for c in hand], vocab["card"], strict=True)
        card_ids[row, :len(hand)] = torch.tensor(ids, dtype=torch.long)
        for col, card in enumerate(hand):
            types[row, col] = vocab["type"][card["type"]]
            targets[row, col] = vocab["target"][card["target_type"]]
            numbers[row, col] = torch.tensor([
                card["cost"], float(card["upgraded"]), float(card["can_play"])
            ])
            for i, (key, value) in enumerate((card.get("stats") or {}).items()):
                effect_ids[row, col, i] = vocab["effect"][key]
                amounts[row, col, i] = value

    return card_ids, types, targets, numbers, effect_ids, amounts


class CardEncoder(nn.Module):
    """Turn a batch of hands into [batch size, hand size, width] vectors."""

    def __init__(self, vocab, width=64):
        super().__init__()
        half, eighth, sixteenth = width // 2, width // 8, width // 16
        self.card = nn.Embedding(len(vocab["card"]), half, padding_idx=0)
        self.card_type = nn.Embedding(len(vocab["type"]), eighth, padding_idx=0)
        self.target = nn.Embedding(len(vocab["target"]), sixteenth, padding_idx=0)
        self.effect = nn.Embedding(len(vocab["effect"]), eighth, padding_idx=0)
        self.project = nn.Linear(half + eighth + sixteenth + 3 + eighth, width)

    def forward(self, card_ids, types, targets, numbers, effect_ids, amounts):
        weighted = self.effect(effect_ids) * amounts.unsqueeze(-1) / 10
        effects = weighted.sum(dim=2)
        features = torch.cat([
            self.card(card_ids), self.card_type(types), self.target(targets),
            numbers, effects,
        ], dim=-1)

        present = card_ids != 0
        vectors = self.project(features)
        return vectors.masked_fill(~present.unsqueeze(-1), 0), present
