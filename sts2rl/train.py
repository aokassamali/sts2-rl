"""Teach the network from moves it already played."""
import torch

from sts2rl.loss import entropy, ppo_loss, total_loss, value_loss


def train_step(network, optimizer, obs, picked, old_chances, residuals, rewards):
    """Change every weight a little, using one batch of saved moves.

    picked, old_chances and residuals were saved when the moves were played. rewards
    has the final reward of each move's fight. Returns the loss before the change.
    """
    scores, guesses = network(obs)
    chances = torch.softmax(scores, dim=1)
    # From each row, take the chance of the move the agent picked.
    rows = torch.arange(len(picked), device=picked.device)
    new_chances = chances[rows, picked]
    loss = total_loss(
        ppo_loss(new_chances, old_chances, residuals),
        value_loss(guesses, rewards),
        entropy(chances),
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
