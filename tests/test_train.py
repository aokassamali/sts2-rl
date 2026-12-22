import unittest

import torch
from torch import nn

from sts2rl.loss import entropy, ppo_loss, total_loss, value_loss
from sts2rl.model import CombatNet
from sts2rl.sim import BENCH, FightSim
from sts2rl.train import train_step


class Table(nn.Module):
    """A stand-in network whose scores and guesses are its weights."""

    def __init__(self, scores, guesses):
        super().__init__()
        self.scores = nn.Parameter(torch.tensor(scores))
        self.guesses = nn.Parameter(torch.tensor(guesses))

    def forward(self, obs):
        return self.scores, self.guesses


class TrainStepTests(unittest.TestCase):
    def test_uses_the_picked_moves(self):
        chances = torch.tensor([[.2, .3, .5], [.7, .2, .1], [.1, .8, .1], [.4, .4, .2]])
        network = Table(chances.log().tolist(), [2.10, 2.30, 1.80, 2.40])
        picked = torch.tensor([2, 0, 1, 1])
        old = torch.tensor([0.5, 0.7, 0.8, 0.4])
        residuals = torch.tensor([0.31, 0.11, 0.61, -0.50])
        rewards = torch.full((4,), 2.41)
        expected = total_loss(ppo_loss(old, old, residuals),
                              value_loss(network.guesses, rewards), entropy(chances))
        gaps = (rewards - network.guesses).abs()

        loss = train_step(network, torch.optim.SGD(network.parameters(), lr=0.1),
                          None, picked, old, residuals, rewards)
        self.assertAlmostEqual(loss, expected.item(), places=5)
        new = torch.softmax(network.scores, dim=1)[torch.arange(4), picked]
        self.assertEqual((new > old).tolist(), [True, True, True, False])
        self.assertTrue(((rewards - network.guesses).abs() < gaps).all())


@unittest.skipUnless(BENCH.is_file(), "Build Sts2Bench with bash scripts/setup_sim.sh")
class CombatNetTests(unittest.TestCase):
    def test_the_draw_pile_changes_the_scores_and_the_guess(self):
        torch.manual_seed(0)
        with FightSim(["SLIMES_NORMAL"], slots=1) as sim:
            network = CombatNet(sim.card_vocab, sim.enemy_vocab)
            obs = sim.reset()
        scores, guess = network(obs)
        draw = obs.copies[0, 0]
        self.assertEqual(draw.sum(), 5)
        draw[:2] = draw[:2].flip(0)    # Same number of cards, but not the same ones.
        changed, new_guess = network(obs)
        legal = obs.moves[2]
        self.assertFalse(torch.allclose(scores[legal], changed[legal]))
        self.assertNotEqual(guess.item(), new_guess.item())

    def test_learns_a_few_real_moves(self):
        torch.manual_seed(0)
        with FightSim(["SLIMES_NORMAL", "SHRINKER_BEETLE_WEAK"], slots=8) as sim:
            network = CombatNet(sim.card_vocab, sim.enemy_vocab)
            obs = sim.reset()
        scores, guesses = network(obs)
        self.assertEqual(scores.shape, obs.moves[2].shape)
        self.assertEqual(guesses.shape, (8,))
        chances = torch.softmax(scores, dim=1).detach()
        self.assertEqual(chances[~obs.moves[2]].count_nonzero(), 0)
        picked = torch.multinomial(chances, 1).squeeze(1)
        old = chances[torch.arange(8), picked]
        residuals = torch.tensor([1.0, -1.0] * 4)
        rewards = torch.tensor([2.0, -1.0] * 4)

        optimizer = torch.optim.Adam(network.parameters(), lr=3e-4)
        before = value_loss(guesses, rewards).item()
        for _ in range(100):
            train_step(network, optimizer, obs, picked, old, residuals, rewards)
        scores, guesses = network(obs)
        self.assertLess(value_loss(guesses, rewards).item(), before / 10)
        self.assertTrue(all(torch.isfinite(w).all() for w in network.parameters()))


if __name__ == "__main__":
    unittest.main()
