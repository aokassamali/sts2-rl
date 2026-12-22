"""Transformer tests on made-up vectors. No game installation needed."""
import unittest

import torch

from sts2rl.model import CombatTransformer


def real(batch, count):
    return torch.ones(batch, count, dtype=torch.bool)


class CombatTransformerTests(unittest.TestCase):
    def setUp(self):
        self.model = CombatTransformer()
        self.player = torch.randn(1, 64)
        self.cards = torch.randn(1, 5, 64)
        self.enemies = torch.randn(1, 2, 64)

    def test_player_five_cards_and_two_enemies_give_eight_vectors(self):
        out, mask = self.model(self.player, self.cards, real(1, 5),
                               self.enemies, real(1, 2))
        self.assertEqual(out.shape, (1, 8, 64))
        self.assertTrue(mask.all())

    def test_padding_cannot_change_a_fight(self):
        alone, _ = self.model(self.player, self.cards[:, :3], real(1, 3),
                              self.enemies[:, :1], real(1, 1))
        # Fill the padded slots with large values so a missing mask is easy to catch.
        cards, enemies = self.cards.repeat(2, 1, 1), self.enemies.repeat(2, 1, 1)
        cards[1, 3:], enemies[1, 1:] = 50, 50
        card_mask, enemy_mask = real(2, 5), real(2, 2)
        card_mask[1, 3:], enemy_mask[1, 1:] = False, False
        together, mask = self.model(self.player.repeat(2, 1), cards, card_mask,
                                    enemies, enemy_mask)
        self.assertEqual(mask.sum(dim=1).tolist(), [8, 5])
        torch.testing.assert_close(alone[0], together[1][mask[1]],
                                   atol=1e-5, rtol=1e-4)
        self.assertEqual(together[~mask].count_nonzero().item(), 0)

    def test_changing_an_enemy_changes_how_a_card_is_read(self):
        inputs = (self.player, self.cards, real(1, 5))
        before, _ = self.model(*inputs, self.enemies, real(1, 2))
        after, _ = self.model(*inputs, torch.randn(1, 2, 64), real(1, 2))
        self.assertFalse(torch.allclose(before[0, 1], after[0, 1]))

    def test_empty_hand(self):
        out, _ = self.model(self.player, torch.zeros(1, 0, 64), real(1, 0),
                            self.enemies, real(1, 2))
        self.assertEqual(out.shape, (1, 3, 64))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
