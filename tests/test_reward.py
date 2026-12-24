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
        self.assertAlmostEqual(run_reward(1, 0, 0, 0), 0.02)
        self.assertEqual([run_reward(0, boss, 0, 0) for boss in (1, 2, 3, 4)], [0.2, 1, 2, 5])
        self.assertEqual(run_reward(0, 0, 0, 0), 0)

    def test_a_whole_run_adds_up(self):
        # Neow is floor 1 and the boss is floor 17.
        dies_on_seven = sum(run_reward(1, 0, 0, 0) for _ in range(6))
        dies_to_boss = sum(run_reward(1, 0, 0, 0) for _ in range(16))
        wins = dies_to_boss + run_reward(0, 1, 0, 0)
        self.assertAlmostEqual(dies_on_seven, 0.12)
        self.assertAlmostEqual(dies_to_boss, 0.32)
        self.assertAlmostEqual(wins, 0.52)

    def test_each_kill_pays_more_than_the_one_before(self):
        kills = [run_reward(0, boss, 0, 0) for boss in (1, 2, 3, 4)]
        self.assertEqual(kills, sorted(kills))
        self.assertEqual(len(set(kills)), 4)

    def test_dying_to_a_boss_pays_for_the_health_removed(self):
        self.assertEqual(run_reward(0, 0, 3, 0), 0)
        self.assertAlmostEqual(run_reward(0, 0, 2, .5), 0.4)
        self.assertAlmostEqual(run_reward(0, 0, 3, .8), 1.28)
        self.assertAlmostEqual(run_reward(1, 0, 4, 1), 0.02 + 4)
        self.assertEqual(run_reward(0, 0, 0, 0), 0)

    def test_winning_beats_everything_else_together(self):
        others = sum(run_reward(1, 0, 0, 0) for _ in range(50)) + sum(run_reward(0, boss, 0, 0) for boss in (1, 2, 3))
        self.assertGreater(run_reward(0, 4, 0, 0), others)

    def test_a_loss_never_pays_as_much_as_the_kill(self):
        for boss in (1, 2, 3, 4):
            self.assertLess(run_reward(0, 0, boss, 1), run_reward(0, boss, 0, 0))

    def test_a_riskier_first_act_can_pay_off(self):
        # Chance of beating each boss in turn.
        def average(*chances):
            return sum(p * run_reward(0, boss, 0, 0) for boss, p in enumerate(chances, 1))
        self.assertGreater(average(.84, .45, .10, .05), average(.95, .50, .06, .02))

    def test_an_unknown_boss_is_an_error(self):
        with self.assertRaises(KeyError):
            run_reward(0, 5, 0, 0)
        with self.assertRaises(KeyError):
            run_reward(0, 0, 5, 0)


if __name__ == "__main__":
    unittest.main()
