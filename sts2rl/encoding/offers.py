"""Add each card's price, pack and enchantment in a run."""
import torch
from torch import nn


def option_packs(card_packs, options=16):
    """Number the options that take a pack. Option 1 takes pack 1, option 2 takes pack 2.

    Take each card's pack, [batch, cards]. Return [batch, options], 0 for other options.
    """
    numbers = torch.arange(1, options + 1, device=card_packs.device)
    exists = (card_packs.unsqueeze(2) == numbers).any(dim=1)      # [batch, options]
    return numbers * exists


class OfferEncoder(nn.Module):
    """An option gets the same pack vector as its cards, so the network can match them."""

    def __init__(self, enchantment_count, width=64):
        super().__init__()
        self.price = nn.Linear(1, width, bias=False)
        self.pack = nn.Embedding(17, width, padding_idx=0)   # packs 1 to 16, 0 = not in a pack
        self.enchantment = nn.Embedding(enchantment_count, width, padding_idx=0)

    def forward(self, cards, card_prices, card_packs, card_enchants, options, option_packs):
        """Return cards [batch, cards, width] and options [batch, options, width], same shapes as before."""
        prices = (card_prices / 100).unsqueeze(-1)           # [batch, cards, 1]
        cards = cards + self.price(prices) + self.pack(card_packs) + self.enchantment(card_enchants)
        options = options + self.pack(option_packs)
        return cards, options
