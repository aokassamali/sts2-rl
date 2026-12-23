"""Check the rule that picks saved positions on hand examples."""
import unittest

import torch

from sts2rl.practice import KINDS, kind_shares, position_weights, win_chance


class PositionTests(unittest.TestCase):
    # Always won, won half the time, never won, never tried.
    wins = torch.tensor([10, 5, 0, 0])
    tries = torch.tensor([10, 10, 10, 0])

    def test_win_chance_starts_at_one_half(self):
        expected = torch.tensor([11 / 12, 6 / 12, 1 / 12, 1 / 2])
        self.assertTrue(torch.allclose(win_chance(self.wins, self.tries), expected))

    def test_half_won_and_untried_positions_outweigh_the_rest(self):
        weights = position_weights(self.wins, self.tries)
        self.assertTrue(torch.allclose(weights, torch.tensor([.1170, .3830, .1170, .3830]), atol=1e-4))
        self.assertAlmostEqual(weights.sum().item(), 1., places=6)
        self.assertGreater(weights[1], weights[0])
        self.assertGreater(weights[1], weights[2])
        self.assertEqual(torch.multinomial(weights, 8, replacement=True).shape, (8,))

    def test_one_loss_does_not_rule_a_position_out(self):
        weights = position_weights(torch.tensor([0, 0]), torch.tensor([1, 0]))
        self.assertGreater(weights[0], 0)
        self.assertGreater(weights[1], weights[0])


class KindTests(unittest.TestCase):
    def test_shares_follow_deaths_above_the_floor(self):
        deaths = torch.tensor([880, 1380, 1180, 230, 150, 5])
        shares = kind_shares(deaths)
        expected = torch.tensor([.2110, .3025, .2659, .0921, .0775, .0509])
        self.assertEqual(len(shares), len(KINDS))
        self.assertTrue(torch.allclose(shares, expected, atol=1e-4))
        self.assertAlmostEqual(shares.sum().item(), 1., places=6)
        self.assertGreaterEqual(shares.min().item(), .05)
        self.assertEqual(shares.argmax().item(), KINDS.index("act2_start"))

    def test_other_floor(self):
        shares = kind_shares(torch.tensor([0., 0, 10, 0, 0, 0]), floor=.1)
        self.assertTrue(torch.allclose(shares, torch.tensor([.1, .1, .5, .1, .1, .1])))

    def test_equal_shares_before_any_death(self):
        shares = kind_shares(torch.zeros(6))
        self.assertTrue(torch.allclose(shares, torch.full((6,), 1 / 6)))


if __name__ == "__main__":
    unittest.main()
