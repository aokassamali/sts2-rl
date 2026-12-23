import unittest

import torch

from sts2rl.encoding.options import OptionEncoder
from sts2rl.encoding.potions import PotionEncoder
from sts2rl.encoding.relics import RelicEncoder
from sts2rl.encoding.situation import SituationEncoder

PICK, REWARD, SHOP, EVENT = 2, 3, 6, 7


class SituationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.relics = RelicEncoder(100)
        self.options = OptionEncoder(14, self.relics, PotionEncoder(65))
        self.encoder = SituationEncoder(10, 40, 7, self.options, self.relics)

    def encode(self, *rows):
        return self.encoder(*torch.tensor(rows).T)

    def test_one_vector_per_run_that_adds_to_the_player(self):
        vectors = self.encode((REWARD, 0, 1, 0, 0), (SHOP, 0, 2, 0, 0), (EVENT, 39, 6, 0, 0))
        self.assertEqual(self.encoder.project.weight.shape, (64, 48))
        self.assertIsNone(self.encoder.project.bias)
        self.assertEqual(vectors.shape, (3, 64))
        self.assertEqual((torch.randn(3, 64) + vectors).shape, (3, 64))

    def test_each_input_changes_the_vector(self):
        base, choice, event, boss, key, relic = self.encode(
            (PICK, 5, 1, 0, 0), (SHOP, 5, 1, 0, 0), (PICK, 6, 1, 0, 0),
            (PICK, 5, 2, 0, 0), (PICK, 5, 1, 1023, 0), (PICK, 5, 1, 0, 99))
        for other in (choice, event, boss, key, relic):
            self.assertFalse(torch.allclose(base, other))

    def test_no_event_and_nothing_asked_add_exactly_zero(self):
        vectors = self.encode((SHOP, 0, 1, 0, 0), (0, 0, 0, 0, 0))
        expected = self.encoder.choice.weight[SHOP] + self.encoder.boss.weight[1]
        self.assertTrue(torch.equal(vectors[0], expected))
        self.assertEqual(vectors[1].count_nonzero().item(), 0)

    def test_the_pick_teaches_the_same_key_and_relic(self):
        self.assertIs(self.encoder.key, self.options.key)
        self.assertIs(self.encoder.relic, self.relics.relic)
        self.encode((SHOP, 0, 1, 0, 0), (PICK, 5, 1, 541, 12)).sum().backward()
        for embedding, row in [(self.encoder.event, 5), (self.options.key, 541), (self.relics.relic, 12)]:
            used = embedding.weight.grad.abs().sum(dim=1).nonzero().flatten()
            self.assertEqual(used.tolist(), [row])


if __name__ == "__main__":
    unittest.main()
