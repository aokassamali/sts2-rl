"""What training tries to make smaller."""
import torch


# How much each piece counts next to ppo_loss. Common PPO starting points.
VALUE_WEIGHT = 0.5
ENTROPY_WEIGHT = 0.01


def value_loss(guesses, reward):
    """Average squared gap between the value head's guesses and what happened.

    guesses has one number per move. reward is a single number for one fight, or a
    tensor shaped like guesses when the moves come from several fights.
    """
    return ((guesses - reward) ** 2).mean()


def policy_loss(chances, residuals):
    """Make moves that beat the value head's guess more likely, and the others less.

    Both have one number per move: the chance the network gave the move it picked,
    and what happened minus the guess.
    """
    return -(torch.log(chances) * residuals).mean()


def ppo_loss(new_chances, old_chances, residuals):
    """policy_loss for training on the same moves several times.

    old_chances were saved when the moves were played. Once a move's chance has gone
    20% in the right direction, clipping stops the push.
    """
    ratio = new_chances / old_chances
    unclipped = ratio * residuals
    clipped = torch.clamp(ratio, 0.8, 1.2) * residuals
    return -torch.min(unclipped, clipped).mean()


def entropy(chances):
    """How unsure the network is, averaged over decisions. chances is [decisions, moves].

    Rewarding a little of this keeps the agent trying moves it has mostly given up on.
    """
    # Fake moves have a chance of 0, and 0 * log(0) is nan.
    logged = torch.log(chances.clamp(min=1e-9))
    return -(chances * logged).sum(dim=1).mean()


def total_loss(ppo, value, unsure):
    """Combine the three pieces. Entropy is subtracted because we want it to go up."""
    return ppo + VALUE_WEIGHT * value - ENTROPY_WEIGHT * unsure
