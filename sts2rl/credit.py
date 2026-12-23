"""Decide how much praise or blame each decision gets."""


def choice_credit(rewards, values, keep=0.95):
    """Return the credit for one run's choices between fights, in order.

    rewards has what each choice earned before the next one, and values has the value
    head's guess at each choice. This is generalized advantage estimation, with keep as
    its lambda and no discount.
    """
    credit = [0] * len(values)
    next_value, next_credit = 0, 0
    for i in reversed(range(len(values))):
        surprise = rewards[i] + next_value - values[i]
        credit[i] = surprise + keep * next_credit
        next_value, next_credit = values[i], credit[i]
    return credit
