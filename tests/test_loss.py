import unittest

import torch

from sts2rl.loss import entropy, policy_loss, ppo_loss, total_loss, value_loss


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


class PolicyLossTests(unittest.TestCase):
    def test_average_over_moves(self):
        chances = torch.tensor([0.5, 0.2, 0.1, 0.6])
        residuals = torch.tensor([0.31, 0.11, 0.61, 0.01])
        loss = policy_loss(chances, residuals)
        self.assertAlmostEqual(loss.item(), 0.4504, places=4)
        # Seeing every move twice must not make the update bigger.
        torch.testing.assert_close(policy_loss(chances.repeat(2), residuals.repeat(2)), loss)

    def test_residual_sign_decides_the_direction(self):
        for residual in (0.31, -0.31):
            scores = torch.zeros(3, requires_grad=True)
            before = torch.softmax(scores, dim=0)
            policy_loss(before[1:2], torch.tensor([residual])).backward()
            after = torch.softmax(scores.detach() - scores.grad, dim=0)
            self.assertEqual((after[1] > before[1]).item(), residual > 0)


class PPOLossTests(unittest.TestCase):
    def setUp(self):
        self.old = torch.tensor([0.5, 0.2, 0.1, 0.6])
        self.residuals = torch.tensor([0.31, 0.11, 0.61, -0.50])

    def test_clip_only_stops_moves_that_went_far_enough(self):
        new = torch.tensor([0.25, 0.22, 0.2, 0.3], requires_grad=True)
        loss = ppo_loss(new, self.old, self.residuals)
        self.assertAlmostEqual(loss.item(), -0.152, places=4)
        loss.backward()
        # Lowering the loss raises a chance when its gradient is negative.
        self.assertTrue((new.grad[:2] < 0).all())
        self.assertEqual(new.grad[2:].tolist(), [0, 0])

    def test_first_pass_matches_policy_loss(self):
        grads = []
        for loss in (lambda new: ppo_loss(new, self.old, self.residuals),
                     lambda new: policy_loss(new, self.residuals)):
            new = self.old.clone().requires_grad_()
            loss(new).backward()
            grads.append(new.grad)
        torch.testing.assert_close(*grads)


class EntropyTests(unittest.TestCase):
    def test_average_over_decisions(self):
        sure, no_idea = [0.97, 0.01, 0.01, 0.01], [0.25] * 4
        self.assertAlmostEqual(entropy(torch.tensor([sure])).item(), 0.1677, places=4)
        self.assertAlmostEqual(entropy(torch.tensor([sure, no_idea])).item(), 0.7770, places=4)

    def test_fake_moves_change_nothing(self):
        real = torch.tensor([[1.0, 2.0]])
        padded = torch.tensor([[1.0, 2.0, float("-inf")]], requires_grad=True)
        result = entropy(torch.softmax(padded, dim=1))
        torch.testing.assert_close(result, entropy(torch.softmax(real, dim=1)))
        result.backward()
        self.assertTrue(torch.isfinite(padded.grad).all())
        self.assertEqual(padded.grad[0, 2].item(), 0)


class TotalLossTests(unittest.TestCase):
    def test_weights_and_signs(self):
        self.assertAlmostEqual(total_loss(-0.152, 0.1201, 0.777), -0.0997, places=4)
        base = total_loss(0, 1, 1)
        self.assertGreater(total_loss(0, 2, 1), base)  # Worse guesses cost more.
        self.assertLess(total_loss(0, 1, 2), base)     # Staying unsure costs less.


if __name__ == "__main__":
    unittest.main()
