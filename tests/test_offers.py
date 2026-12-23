import unittest

import torch

from sts2rl.encoding.offers import OfferEncoder, option_packs


class OfferTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.encoder = OfferEncoder(25)
        self.cards, self.options = torch.zeros(3, 32, 64), torch.zeros(3, 16, 64)
        # The server sends whole numbers.
        self.prices = torch.zeros(3, 32, dtype=torch.int32)
        self.packs = torch.zeros(3, 32, dtype=torch.long)
        self.enchants = torch.zeros_like(self.packs)
        self.prices[0, :3] = torch.tensor([50, 150, 0])                # A shop.
        self.packs[1, :6] = torch.tensor([1, 1, 1, 2, 2, 2])           # Two packs of three.

    def encode(self):
        return self.encoder(self.cards, self.prices, self.packs, self.enchants,
                            self.options, option_packs(self.packs))

    def test_shapes_stay_the_same(self):
        cards, options = self.encode()
        self.assertEqual(cards.shape, (3, 32, 64))
        self.assertEqual(options.shape, (3, 16, 64))

    def test_price_changes_a_card_and_free_adds_nothing(self):
        cards, _ = self.encode()
        torch.testing.assert_close(cards[0, 1], 3 * cards[0, 0])       # 150 gold and 50 gold
        torch.testing.assert_close(cards[0, 0], self.encoder.price.weight[:, 0] / 2)
        self.assertEqual(cards[0, 2:].count_nonzero().item(), 0)
        self.assertEqual(cards[2].count_nonzero().item(), 0)

    def test_an_option_carries_the_mark_of_its_own_cards(self):
        cards, options = self.encode()
        torch.testing.assert_close(options[1, 0], cards[1, 0])
        torch.testing.assert_close(options[1, 1], cards[1, 3])
        self.assertFalse(torch.allclose(options[1, 0], options[1, 1]))

    def test_only_the_enchanted_card_changes(self):
        before, options = self.encode()
        self.enchants[2, 0] = 24
        after, same = self.encode()
        self.assertTrue(torch.equal(options, same))
        self.assertEqual((after != before).any(dim=2).nonzero().tolist(), [[2, 0]])
        torch.testing.assert_close(after[2, 0], self.encoder.enchantment.weight[24])
        after.sum().backward()
        used = self.encoder.enchantment.weight.grad.abs().sum(dim=1).nonzero().flatten()
        self.assertEqual(used.tolist(), [24])

    def test_other_options_stay_the_same(self):
        self.assertEqual(option_packs(self.packs)[1].tolist(), [1, 2] + [0] * 14)
        _, options = self.encode()
        self.assertEqual(options[1, 2:].count_nonzero().item(), 0)
        self.assertEqual(options[[0, 2]].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
