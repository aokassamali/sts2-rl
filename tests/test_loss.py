import unittest

import torch

from sts2rl.loss import value_loss


class ValueLossTests(unittest.TestCase):
    def setUp(self):
        self.guesses = torch.tensor([2.10, 2.30, 1.80, 2.40])

    def test_average_squared_residual(self):
        self.assertAlmostEqual(value_loss(self.guesses, 2.41).item(), 0.1201, places=4)
        self.assertEqual(value_loss(torch.full((4,), 2.0), 2.0).item(), 0)

    def test_moves_from_two_fights(self):
        rewards = torch.tensor([2.41, 2.41, -1, -1])
        expected = (0.31**2 + 0.11**2 + 2.8**2 + 3.4**2) / 4
        self.assertAlmostEqual(value_loss(self.guesses, rewards).item(), expected, places=4)

    def test_one_step_moves_guesses_toward_the_reward(self):
        guesses = self.guesses.clone().requires_grad_()
        value_loss(guesses, 2.41).backward()
        after = guesses.detach() - 0.1 * guesses.grad
        self.assertTrue(((after - 2.41).abs() < (self.guesses - 2.41).abs()).all())

    @unittest.skipUnless(torch.cuda.is_available(), "No CUDA device")
    def test_gpu(self):
        self.assertAlmostEqual(value_loss(self.guesses.cuda(), 2.41).item(), 0.1201, places=4)


if __name__ == "__main__":
    unittest.main()
