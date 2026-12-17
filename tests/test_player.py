"""Player preprocessing tests. No game or PyTorch installation needed."""
import math
import unittest

from sts2rl.encoding.player import calculate_incoming_damage, player_features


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
