"""Pick which saved positions to practice."""
import torch

KINDS = ("act1_boss", "act2_start", "act2_boss", "act3_start", "final_boss_1", "final_boss_2")


def win_chance(wins, tries):
    """Share of restarts won, pulled toward one half while a position has few tries.

    wins, tries: one number per saved position (256 of them) -> one chance per position
    """
    return (wins + 1) / (tries + 2)


def position_weights(wins, tries):
    """Chance of picking each saved position of one kind. Adds to 1.

    wins, tries: one number per saved position -> one weight per position
    """
    chance = win_chance(wins, tries)
    weight = chance * (1 - chance)
    return weight / weight.sum()


def kind_shares(deaths, floor=0.05):
    """Share of restarts for each kind. Adds to 1, and no kind gets less than floor.

    deaths: 6 numbers, full games that died in each kind's stretch -> 6 shares
    """
    total = deaths.sum()
    if total == 0:
        return torch.full((len(deaths),), 1 / len(deaths))
    return floor + (1 - len(deaths) * floor) * deaths / total
