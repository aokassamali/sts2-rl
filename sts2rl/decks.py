"""Random Ironclad decks to practice with."""
import random


STARTER = ["CARD.STRIKE_IRONCLAD"] * 5 + ["CARD.DEFEND_IRONCLAD"] * 4 + ["CARD.BASH"]


def practice_cards(ironclad):
    """Cards a deck can gain. ironclad is FightSim's list of (id, rarity).

    check_decks.py matched all 82 against the real game, unupgraded.
    """
    return sorted(card for card, _ in ironclad if card not in STARTER)


def random_deck(seed, cards, most=15):
    """The starting deck plus 0 to `most` random cards. The same seed gives the same deck."""
    rng = random.Random(f"deck {seed}")
    return STARTER + rng.choices(cards, k=rng.randint(0, most))
