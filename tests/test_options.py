import unittest

import torch

from sts2rl.encoding.options import OptionEncoder
from sts2rl.encoding.potions import PotionEncoder
from sts2rl.encoding.relics import RelicEncoder

HEAL, RELIC, POTION = 1, 8, 9


class OptionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.relics, self.potions = RelicEncoder(100), PotionEncoder(65)
        self.encoder = OptionEncoder(14, self.relics, self.potions)
        self.options = {name: torch.zeros(3, 16, dtype=torch.long)
                        for name in ("kinds", "keys", "relic_ids", "potion_ids",
                                     "prices", "gold", "hp", "max_hp")}
        # The first run is in a shop, the second at a rest site, the third in a fight.
        self.options["kinds"][0, :2] = torch.tensor([RELIC, POTION])
        self.options["relic_ids"][0, 0] = 57
        self.options["potion_ids"][0, 1] = 12
        self.options["prices"][0, :2] = torch.tensor([150, 50])
        self.options["kinds"][1, 0] = HEAL

    def test_shapes_and_mask(self):
        vectors, present = self.encoder(**self.options)
        self.assertEqual(vectors.shape, (3, 16, 64))
        # Heal has no key, relic, potion or price, and is still real.
        self.assertEqual(present.nonzero().tolist(), [[0, 0], [0, 1], [1, 0]])
        self.assertTrue((vectors[~present] == 0).all())

    def test_every_input_matters(self):
        before, _ = self.encoder(**self.options)
        for name in self.options:
            changed = {k: v.clone() for k, v in self.options.items()}
            changed[name][0, 0] += 3
            after, _ = self.encoder(**changed)
            self.assertFalse(torch.allclose(before[0, 0], after[0, 0]), name)
            torch.testing.assert_close(before[1], after[1])

    def test_prices_and_signed_changes_are_scaled(self):
        seen = []
        self.encoder.project.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
        self.options["gold"][1, 0] = -50
        self.options["hp"][1, 0] = 15
        self.options["max_hp"][1, 0] = -3
        self.encoder(**self.options)
        self.assertEqual(seen[0].shape, (3, 16, 92))
        torch.testing.assert_close(seen[0][:2, 0, -4:], torch.tensor([
            [1.5, 0, 0, 0], [0, -0.5, 1.5, -0.3],
        ]))

    def test_shares_relics_and_potions(self):
        vectors, _ = self.encoder(**self.options)
        vectors.pow(2).sum().backward()
        self.assertEqual(self.relics.relic.weight.grad.abs().sum(dim=1).nonzero().tolist(), [[57]])
        self.assertEqual(self.potions.potion.weight.grad.abs().sum(dim=1).nonzero().tolist(), [[12]])


if __name__ == "__main__":
    unittest.main()
