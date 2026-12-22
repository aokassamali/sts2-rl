import json
from pathlib import Path
import tempfile
import unittest

import torch

from sts2rl.decks import STARTER, practice_cards, random_deck
from sts2rl.progress import write_page
from sts2rl.reward import fight_reward
from sts2rl.sim import Result
from train_combat import by_group, split_finished, summary, training_fights, tree


def ended(number, outcome, hp=40, encounter="A"):
    return Result(number, encounter, "0", outcome, hp, 80, 5, 20, None)


class BatchTests(unittest.TestCase):
    def test_moves_wait_for_their_fight_to_end(self):
        fight = torch.tensor([7, 8, 9, 10, 7, 8])
        obs, picked = torch.arange(6), torch.arange(6) * 10
        moves = (obs, picked, picked, picked, fight)
        results = [ended(7, 1), ended(9, 2, hp=0), ended(10, 4)]
        finished, rewards, waiting = split_finished(moves, results, "cpu")
        self.assertEqual(finished[4].tolist(), [7, 9, 7])
        self.assertEqual(finished[1].tolist(), [0, 20, 40])
        win = fight_reward(True, 40, 80)
        torch.testing.assert_close(rewards, torch.tensor([win, -1, win]))
        # Fight 8 is still running. Fight 10 crashed, so nobody learns from it.
        self.assertEqual(waiting[4].tolist(), [8, 8])

        # The next batch ends fight 8. Its earlier moves get the same reward.
        later = tuple(torch.cat([w, torch.tensor([v])]) for w, v in zip(waiting, (6, 60, 60, 60, 8)))
        finished, rewards, waiting = split_finished(later, [ended(8, 2, hp=0)], "cpu")
        self.assertEqual(finished[1].tolist(), [10, 50, 60])
        self.assertEqual(rewards.tolist(), [-1, -1, -1])
        self.assertEqual(len(waiting[4]), 0)

    def test_tree_keeps_the_structure(self):
        data = (torch.ones(2), dict(a=torch.zeros(3)))
        doubled = tree(lambda x: x * 2, data)
        self.assertEqual(doubled[0].tolist(), [2, 2])
        self.assertEqual(list(doubled[1]), ["a"])

    def test_errors_are_not_losses(self):
        results = [ended(0, 1), ended(1, 2, hp=0), ended(2, 4), ended(3, 3, encounter="B")]
        stats = summary(results)
        self.assertEqual((stats["fights"], stats["win_rate"], stats["hp_when_won"], stats["bad"]),
                         (2, 0.5, 40, 2))
        self.assertEqual(by_group(results), dict(A=0.5))


class DeckTests(unittest.TestCase):
    def test_random_decks(self):
        cards = practice_cards([("CARD.BASH", "Basic"), ("CARD.B", "Rare"), ("CARD.A", "Common")])
        self.assertEqual(cards, ["CARD.A", "CARD.B"])
        decks = [random_deck(i, cards) for i in range(200)]
        self.assertEqual(decks, [random_deck(i, cards) for i in range(200)])
        self.assertTrue(all(d[:10] == STARTER for d in decks))
        self.assertEqual({len(d) - 10 for d in decks}, set(range(16)))

    def test_training_fights_continue_after_a_restart(self):
        fights = training_fights(["X", "Y"], None, 100)
        self.assertEqual([next(fights) for _ in range(3)], [("X", "100", 80), ("Y", "101", 80), ("X", "102", 80)])
        fight = next(training_fights(["X"], ["CARD.A"], 7))
        self.assertEqual(fight, ("X", "7", 80, random_deck(7, ["CARD.A"])))


class ProgressPageTests(unittest.TestCase):
    def test_page_before_and_after_the_first_results(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "first-run"
            folder.mkdir()
            write_page(folder, "training", 0, 60)
            (folder / "log.csv").write_text("minutes,moves,win_rate,entropy\n" + "".join(
                f"{i / 10},{i * 100},0.5,1.0\n" for i in range(1000)))
            row = dict(player="network", groups={"</script>": 1.0})
            (folder / "tests.jsonl").write_text(json.dumps(row) + "\n")
            write_page(folder, "finished", 60, 60)
            page = (folder / "progress.html").read_text()
            data = json.loads(page.split("const D = ", 1)[1].split(";\n", 1)[0])
            self.assertEqual((data["name"], data["state"], data["moves"]), ("first run", "finished", 99900))
            self.assertLessEqual(len(data["log"]), 150)
            self.assertEqual(data["tests"], [row])
            self.assertEqual(page.count("</script>"), 1)


if __name__ == "__main__":
    unittest.main()
