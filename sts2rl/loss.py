"""What training tries to make smaller."""


def value_loss(guesses, reward):
    """Average squared gap between the value head's guesses and what happened.

    guesses has one number per move. reward is a single number for one fight, or a
    tensor shaped like guesses when the moves come from several fights.
    """
    return ((guesses - reward) ** 2).mean()
