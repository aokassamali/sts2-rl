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
# 1 and 2 = the bosses of Acts 1 and 2, 3 = the first final boss, 4 = the last boss (the win); 0 = no boss.
BOSS_REWARD = {0: 0, 1: 0.2, 2: 1, 3: 2, 4: 5}
# Dying to a boss pays this part of its kill reward, times the share of its health removed.
LOSS_SHARE = 0.8
LOSS_REWARD = {boss: LOSS_SHARE * reward for boss, reward in BOSS_REWARD.items()}


def run_reward(floors_climbed, boss_beaten, boss_lost, share):
    """Score one choice in a full run by the floors it climbed and the boss it beat or died to, if any.

    boss_lost: the boss the game just died to, 0 if none. share: part of that boss's health removed, 0 to 1.
    HP is not rewarded: low HP already hurts in the next fight.
    """
    return floors_climbed * FLOOR_REWARD + BOSS_REWARD[boss_beaten] + LOSS_REWARD[boss_lost] * share
