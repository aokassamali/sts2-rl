"""Player feature and encoder tests. No game installation needed."""
import math
import unittest

import torch

from sts2rl.encoding.enemies import EnemyEncoder, build_enemy_vocabs, encode_enemies
from sts2rl.encoding.player import (
    PlayerEncoder, calculate_incoming_damage, player_features,
)


class PlayerTests(unittest.TestCase):
    def test_mixed_intents_and_missing_hits(self):
        enemies = [
            {"intents": [{"type": "Attack", "damage": 5, "hits": 3},
                         {"type": "Debuff"}]},
            {"intents": [{"type": "Attack", "damage": 8}]},
            {"intents": None},
        ]
        self.assertEqual(calculate_incoming_damage(enemies), 23)

    def test_reported_total_takes_precedence(self):
        intent = {"damage": 5, "hits": 3, "total_damage": 14}
        self.assertEqual(calculate_incoming_damage([{"intents": [intent]}]), 14)

    def test_feature_order_and_scaling(self):
        features = player_features(hp=57, max_hp=80, block=12, energy=2,
                                   max_energy=3, gold=153, combat_round=4,
                                   ascension=0, act=1, floor=8, incoming_damage=23)
        expected = [0.57, 0.80, 0.12, 0.23, 0.46, 2 / 3, 1.0,
                    math.log(154) / math.log(101), 0.4, 0, 1 / 3, 0.16]
        self.assertEqual(len(features), 12)
        for actual, target in zip(features, expected):
            self.assertAlmostEqual(actual, target)

    def test_projected_hp_stays_between_zero_and_current_hp(self):
        for block, incoming, expected_hp in [
            (30, 10, 57),  # Excess block cannot heal.
            (10, 10, 57),
            (10, 67, 0),
            (10, 90, 0),   # Overkill cannot make HP negative.
        ]:
            with self.subTest(block=block, incoming=incoming):
                features = player_features(hp=57, max_hp=120, block=block, energy=0,
                                           max_energy=3, gold=0, combat_round=1,
                                           ascension=0, act=1, floor=1,
                                           incoming_damage=incoming)
                self.assertEqual(features[4], expected_hp / 100)
                self.assertEqual(features[1], 1.2)
                self.assertEqual(features[7], 0)


class PlayerEncoderTests(unittest.TestCase):
    def setUp(self):
        slime = dict(id="MONSTER.SLIME", hp=12, max_hp=15, block=0, intents=None,
                     powers=[{"id": "POWER.STRENGTH", "amount": 4},
                             {"id": "POWER.WEAK", "amount": 1}])
        self.battles = [[slime]]
        self.vocab = build_enemy_vocabs(self.battles)
        self.enemies = EnemyEncoder(self.vocab)
        self.encoder = PlayerEncoder(self.enemies.power_encoder)
        self.strength = self.vocab["power"]["POWER.STRENGTH"]
        self.weak = self.vocab["power"]["POWER.WEAK"]

    def test_one_vector_per_player(self):
        stats = torch.rand(3, 12)
        vectors = self.encoder(stats, torch.full((3, 1, 2), self.strength),
                               torch.ones(3, 1, 2))
        self.assertEqual(vectors.shape, (3, 64))

    def test_no_powers_matches_padded_powers(self):
        # Give every padded slot a nonzero bias so a missing mask is easy to catch.
        with torch.no_grad():
            self.encoder.power_encoder.power_mlp[-1].bias.fill_(1)
        stats = torch.rand(1, 12)
        none = self.encoder(stats, torch.zeros(1, 1, 0, dtype=torch.long),
                            torch.zeros(1, 1, 0))
        padded = self.encoder(stats, torch.zeros(1, 1, 3, dtype=torch.long),
                              torch.zeros(1, 1, 3))
        torch.testing.assert_close(none, padded)

    def test_stats_power_type_and_amount_all_matter(self):
        def encode(stat, power, amount):
            return self.encoder(torch.full((1, 12), stat), torch.tensor([[[power]]]),
                                torch.tensor([[[amount]]]))
        base = encode(0.5, self.strength, 2.0)
        for changed in (encode(0.6, self.strength, 2.0), encode(0.5, self.weak, 2.0),
                        encode(0.5, self.strength, 3.0)):
            self.assertFalse(torch.allclose(base, changed))

    def test_player_and_enemies_train_the_same_power_weights(self):
        table = self.enemies.power_encoder.power.weight
        self.assertIs(self.encoder.power_encoder.power.weight, table)
        self.encoder(torch.rand(1, 12), torch.tensor([[[self.strength]]]),
                     torch.ones(1, 1, 1)).square().sum().backward()
        from_player = table.grad.clone()
        self.assertGreater(from_player[self.strength].abs().sum().item(), 0)
        vectors, _ = self.enemies(**encode_enemies(self.battles, self.vocab))
        vectors.square().sum().backward()
        self.assertFalse(torch.equal(table.grad[self.strength],
                                     from_player[self.strength]))


if __name__ == "__main__":
    unittest.main()
