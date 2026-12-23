"""Score finished fights and full runs for training."""
from math import sqrt


# How much HP left matters next to just winning. At 2, the agent should accept
# about a 20% risk of dying to finish at 60 HP instead of 20 (out of 80).
HP_WEIGHT = 2


def fight_reward(won, hp, max_hp):
    """Return -1 for a loss, or 1 to 3 for a win. Use the HP after Burning Blood heals."""
    if not won:
        return -1
    else:
        return 1 + HP_WEIGHT * sqrt(hp / max_hp)


FLOOR_REWARD = 0.02
BOSS_REWARD = {0: 0, 1: 0.2, 2: 0.5, 3: 3}    # by act; 0 = no boss beaten, 3 = won the game


def run_reward(floors_climbed, boss_beaten):
    """Score one choice in a full run by the floors it climbed and the boss it beat, if any.

    HP is not rewarded: low HP already hurts in the next fight.
    """
    return floors_climbed * FLOOR_REWARD + BOSS_REWARD[boss_beaten]
