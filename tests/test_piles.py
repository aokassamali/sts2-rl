import unittest

import torch
from torch import nn

from sts2rl.encoding.piles import PileEncoder


class PileEncoderTests(unittest.TestCase):
    def test_adds_up_copies(self):
        encoder = PileEncoder()
        encoder.mix = nn.Identity()
        nn.init.zeros_(encoder.which)
        cards = torch.zeros(2, 40, 64)
        cards[:, 0, 0] = 1    # Strike is [1, 0, ...]
        cards[:, 1, 1] = 2    # Bash is [0, 2, ...]
        copies = torch.zeros(2, 3, 40)
        copies[0, 0, :2] = torch.tensor([3., 1.])    # Draw: 3 Strikes and 1 Bash
        copies[0, 1, 0] = 1                          # Discard: 1 Strike

        piles = encoder(cards, copies) * 10
        self.assertEqual(piles.shape, (2, 3, 64))
        torch.testing.assert_close(piles[0, :, :2], torch.tensor([[3., 2.], [1., 0.], [0., 0.]]))
        self.assertFalse(piles[1].any())             # The other fight's piles are empty.

    def test_same_cards_differ_by_pile(self):
        cards, copies = torch.randn(1, 40, 64), torch.ones(1, 3, 40)
        draw, discard, exhaust = PileEncoder()(cards, copies)[0]
        self.assertFalse(torch.allclose(draw, discard))
        self.assertFalse(torch.allclose(discard, exhaust))


if __name__ == "__main__":
    unittest.main()
