import unittest

import torch

from sts2rl.encoding.situation import SituationEncoder

REWARD, SHOP, EVENT = 3, 6, 7


class SituationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.encoder = SituationEncoder(choice_count=10, event_count=40, boss_count=7)

    def encode(self, *rows):
        return self.encoder(*torch.tensor(rows).T)

    def test_one_vector_per_run_that_adds_to_the_player(self):
        vectors = self.encode((REWARD, 0, 1), (SHOP, 0, 2), (EVENT, 39, 6))
        self.assertEqual(vectors.shape, (3, 64))
        self.assertEqual((torch.randn(3, 64) + vectors).shape, (3, 64))

    def test_choice_event_and_boss_each_change_the_vector(self):
        base, choice, event, boss = self.encode(
            (EVENT, 5, 1), (SHOP, 5, 1), (EVENT, 6, 1), (EVENT, 5, 2))
        for other in (choice, event, boss):
            self.assertFalse(torch.allclose(base, other))

    def test_no_event_adds_nothing(self):
        vectors = self.encode((SHOP, 0, 1))
        expected = self.encoder.choice.weight[SHOP] + self.encoder.boss.weight[1]
        torch.testing.assert_close(vectors[0], expected)

    def test_no_event_stays_zero_while_learning(self):
        self.encode((SHOP, 0, 1), (EVENT, 5, 1)).sum().backward()
        self.assertEqual(self.encoder.event.weight.grad[0].count_nonzero().item(), 0)
        self.assertGreater(self.encoder.event.weight.grad[5].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
