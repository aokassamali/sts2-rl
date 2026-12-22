"""What training tries to make smaller."""
import torch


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
