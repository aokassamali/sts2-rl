import unittest

import torch

from sts2rl.encoding.rooms import RoomEncoder

MONSTER, ELITE = 5, 6


class RoomTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.encoder = RoomEncoder(8)
        self.types = torch.zeros(3, 7, dtype=torch.long)
        # The server sends whole numbers.
        self.ahead = torch.zeros(3, 7, 8, 2, dtype=torch.int32)
        self.types[0, :2] = torch.tensor([ELITE, MONSTER])
        self.types[1, 0] = ELITE

    def test_shapes_and_mask(self):
        vectors, present = self.encoder(self.types, self.ahead)
        self.assertEqual(vectors.shape, (3, 7, 64))
        self.assertEqual(present.sum(dim=1).tolist(), [2, 1, 0])
        self.assertTrue((vectors[~present] == 0).all())

    def test_same_room_different_path(self):
        vectors, _ = self.encoder(self.types, self.ahead)
        torch.testing.assert_close(vectors[0, 0], vectors[1, 0])
        self.ahead[1, 0, 3, 1] = 2    # Up to two rest sites after the second run's elite.
        vectors, _ = self.encoder(self.types, self.ahead)
        self.assertFalse(torch.allclose(vectors[0, 0], vectors[1, 0]))

    def test_fewest_and_most_are_different_inputs(self):
        self.ahead[0, 0, 3] = torch.tensor([0, 2])
        self.ahead[1, 0, 3] = torch.tensor([2, 0])
        vectors, _ = self.encoder(self.types, self.ahead)
        self.assertFalse(torch.allclose(vectors[0, 0], vectors[1, 0]))

    def test_counts_are_scaled(self):
        seen = []
        self.encoder.project.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
        self.ahead[0, 0, 7, 1] = 5    # The last number in the flattened list.
        self.encoder(self.types, self.ahead)
        self.assertEqual(seen[0].shape, (3, 7, 32))
        self.assertEqual(seen[0][0, 0, -1].item(), 1)


if __name__ == "__main__":
    unittest.main()
