import unittest

import torch

from sts2rl.encoding.potions import PotionEncoder


class PotionTests(unittest.TestCase):
    def test_vectors_and_mask(self):
        torch.manual_seed(0)
        ids = torch.zeros(3, 8, dtype=torch.long)
        ids[0, :2] = torch.tensor([12, 30])
        ids[1, 5] = 12    # A gap: slots can empty in any order.
        vectors, present = PotionEncoder(65)(ids)
        self.assertEqual(vectors.shape, (3, 8, 64))
        self.assertEqual(present.nonzero().tolist(), [[0, 0], [0, 1], [1, 5]])
        self.assertTrue((vectors[~present] == 0).all())
        torch.testing.assert_close(vectors[0, 0], vectors[1, 5])
        self.assertFalse(torch.allclose(vectors[0, 0], vectors[0, 1]))


if __name__ == "__main__":
    unittest.main()
