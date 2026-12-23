"""Decide how much praise or blame each decision gets."""


def choice_credit(rewards, values, value_after=0, keep=0.95):
    """Return the credit for each decision, in order.

    Use it on one run's choices between fights, or on the moves of one fight. rewards has
    what each decision earned before the next one, and values has the value head's guess at
    each decision. value_after is the guess right after the last one, or 0 if the run ended.
    This is generalized advantage estimation, with keep as its lambda and no discount.
    """
    credit = [0] * len(values)
    next_value, next_credit = value_after, 0
    for i in reversed(range(len(values))):
        surprise = rewards[i] + next_value - values[i]
        credit[i] = surprise + keep * next_credit
        next_value, next_credit = values[i], credit[i]
    return credit


def value_target(credit, value):
    """Return what the value head should have guessed."""
    return credit + value
