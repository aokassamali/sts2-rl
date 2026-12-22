"""Reward tests. No game installation needed."""
import unittest

from sts2rl.reward import fight_reward


class FightRewardTests(unittest.TestCase):
    def test_known_results(self):
        self.assertEqual(fight_reward(False, 0, 80), -1)
        self.assertAlmostEqual(fight_reward(True, 20, 80), 2)
        self.assertAlmostEqual(fight_reward(True, 80, 80), 3)

    def test_dying_costs_more_than_any_hp_loss(self):
        full, barely = fight_reward(True, 80, 80), fight_reward(True, 1, 80)
        self.assertGreater(barely - fight_reward(False, 0, 80), full - barely)

    def test_losing_ten_hp_hurts_more_when_low(self):
        high = fight_reward(True, 70, 80) - fight_reward(True, 60, 80)
        low = fight_reward(True, 15, 80) - fight_reward(True, 5, 80)
        self.assertGreater(low, high)


if __name__ == "__main__":
    unittest.main()
