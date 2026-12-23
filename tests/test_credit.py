"""Credit tests. No game installation needed."""
import unittest

from sts2rl.credit import choice_credit, value_target

GUESSES = [0.70, 0.78, 0.82]    # Take an elite, pick a card, rest before the boss.
BEAT_BOSS, LOST = [0.02, 0, 1.02], [0.02, 0, 0.02]


class ChoiceCreditTests(unittest.TestCase):
    def check(self, credit, expected):
        self.assertEqual(len(credit), len(expected))
        for got, want in zip(credit, expected):
            self.assertAlmostEqual(got, want)

    def test_known_results(self):
        self.check(choice_credit(BEAT_BOSS, GUESSES), [0.3185, 0.23, 0.20])
        self.check(choice_credit(LOST, GUESSES), [-0.584, -0.72, -0.80])

    def test_keeping_nothing_leaves_each_choice_its_own_surprise(self):
        self.check(choice_credit(BEAT_BOSS, GUESSES, keep=0), [0.10, 0.04, 0.20])
        self.check(choice_credit(LOST, GUESSES, keep=0), [0.10, 0.04, -0.80])

    def test_keeping_everything_compares_the_whole_rest_of_the_run_to_the_guess(self):
        self.check(choice_credit(BEAT_BOSS, GUESSES, keep=1), [1.04 - 0.70, 1.02 - 0.78, 1.02 - 0.82])

    def test_perfect_guesses_leave_no_credit(self):
        self.check(choice_credit(BEAT_BOSS, [1.04, 1.02, 1.02]), [0, 0, 0])

    def test_a_fight_is_judged_by_the_guess_after_it(self):
        moves = [0.60, 0.66, 0.58]
        self.check(choice_credit([0, 0, 0], moves, value_after=0.70), [0.0923, 0.034, 0.12])
        self.check(choice_credit([0, 0, 0], moves), [-0.53945, -0.631, -0.58])

    def test_the_target_is_the_guess_corrected_by_the_credit(self):
        self.assertAlmostEqual(value_target(0.0923, 0.60), 0.6923)
        self.assertAlmostEqual(value_target(-0.53945, 0.60), 0.06055)


if __name__ == "__main__":
    unittest.main()
