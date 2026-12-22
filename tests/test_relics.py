import unittest

import torch

from sts2rl.encoding.relics import RelicEncoder


class RelicTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.encoder = RelicEncoder(100)
        self.ids = torch.zeros(3, 24, dtype=torch.long)
        self.counters = torch.zeros(3, 24)
        self.ids[0, :2] = torch.tensor([57, 9])
        self.ids[1, 0] = 57
        self.counters[0, 1] = 9

    def test_shapes_and_mask(self):
        vectors, present = self.encoder(self.ids, self.counters)
        self.assertEqual(vectors.shape, (3, 24, 64))
        self.assertEqual(present.sum(dim=1).tolist(), [2, 1, 0])

    def test_empty_slots_are_zero(self):
        vectors, present = self.encoder(self.ids, self.counters)
        self.assertTrue((vectors[~present] == 0).all())
        self.assertTrue((vectors[present] != 0).any(dim=1).all())

    def test_same_relic_same_vector(self):
        vectors, _ = self.encoder(self.ids, self.counters)
        torch.testing.assert_close(vectors[0, 0], vectors[1, 0])

    def test_counter_changes_only_its_own_relic(self):
        before, _ = self.encoder(self.ids, self.counters)
        self.counters[0, 1] = 3
        after, _ = self.encoder(self.ids, self.counters)
        self.assertFalse(torch.equal(before[0, 1], after[0, 1]))
        torch.testing.assert_close(before[0, 0], after[0, 0])

    def test_learning_reaches_the_embedding(self):
        vectors, _ = self.encoder(self.ids, self.counters)
        vectors.pow(2).sum().backward()
        used = self.encoder.relic.weight.grad.abs().sum(dim=1).nonzero().flatten()
        self.assertEqual(used.tolist(), [9, 57])


if __name__ == "__main__":
    unittest.main()
