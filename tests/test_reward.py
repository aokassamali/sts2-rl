"""Reward tests. No game installation needed."""
import unittest

from sts2rl.reward import fight_reward, run_reward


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


class RunRewardTests(unittest.TestCase):
    def test_one_choice(self):
        self.assertAlmostEqual(run_reward(1, 0), 0.02)
        self.assertEqual([run_reward(0, act) for act in (1, 2, 3)], [0.2, 0.5, 3])
        self.assertEqual(run_reward(0, 0), 0)

    def test_a_whole_run_adds_up(self):
        # Neow is floor 1 and the boss is floor 17.
        dies_on_seven = sum(run_reward(1, 0) for _ in range(6))
        dies_to_boss = sum(run_reward(1, 0) for _ in range(16))
        wins = dies_to_boss + run_reward(0, 1)
        self.assertAlmostEqual(dies_on_seven, 0.12)
        self.assertAlmostEqual(dies_to_boss, 0.32)
        self.assertAlmostEqual(wins, 0.52)

    def test_winning_beats_everything_else_together(self):
        others = sum(run_reward(1, 0) for _ in range(50)) + run_reward(0, 1) + run_reward(0, 2)
        self.assertGreater(run_reward(0, 3), others)

    def test_a_riskier_first_act_can_pay_off(self):
        # Chance of beating each act's boss.
        def average(*chances):
            return sum(p * run_reward(0, act) for act, p in enumerate(chances, 1))
        self.assertGreater(average(.84, .45, .30), average(.95, .50, .20))

    def test_an_unknown_boss_is_an_error(self):
        with self.assertRaises(KeyError):
            run_reward(0, 4)


if __name__ == "__main__":
    unittest.main()
