"""Stable integer IDs for card names or the CLI's card IDs."""


def build_vocab(cards):
    """Build once from the full collection of card IDs before training."""
    card_to_id = {"<PAD>": 0, "<UNK>": 1}

    for card in sorted(set(cards)):
        if card not in card_to_id:
            card_to_id[card] = len(card_to_id)

    return card_to_id


def encode_cards(cards, card_to_id, *, strict=False):
    """Keep one ID per input card, including duplicates, in the same order."""
    if strict:
        # An unexpected ID during development should point us to a catalog mismatch.
        return [card_to_id[card] for card in cards]
    unknown_id = card_to_id["<UNK>"]
    return [card_to_id.get(card, unknown_id) for card in cards]


def build_card_vocabs(catalog):
    """Each kind of label gets its own embedding table."""
    if not catalog:
        raise ValueError("The engine returned an empty card catalog")
    return {
        "card": build_vocab(c["id"] for c in catalog),
        "type": build_vocab(c["type"] for c in catalog),
        "target": build_vocab(c["target_type"] for c in catalog),
        "effect": build_vocab(key for c in catalog for key in c["effects"]),
    }
