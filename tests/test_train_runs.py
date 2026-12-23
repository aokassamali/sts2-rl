"""Act 1 rollouts, credit and training."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from score_runs import Run
from sts2rl.agents.fight_net import CHECKPOINT, copy_fight_weights
from sts2rl.loss import total_loss
from sts2rl.model import RunNet
from sts2rl.progress import write_page
from sts2rl.run_training import Batch, in_fight, learn, piece_credit, play_batch, split_pieces, standardize
from sts2rl.sim import BENCH, Observation, RunResult, RunSim
from train_combat import tree
from train_runs import rules_rate, save, start, summary, training_seeds


class Script:
    """One slot. Each letter is a screen, and ends maps move numbers to outcomes."""
    run_vocab = {"choice": dict(fight=1, card_pick=2, card_reward=3, map=4)}

    def __init__(self, screens, floors, guesses, ends, forced=()):
        self.i = self.number = 0
        self.ends = ends
        self.floors = floors
        n = len(screens) + 1
        ids = torch.arange(n)
        stats = torch.zeros(n, 12)
        stats[:, 0] = torch.tensor(guesses + [0.])
        stats[:, 11] = torch.tensor(floors + [1]) / 50
        masks = torch.ones(n, 2, dtype=torch.bool)
        masks[list(forced), 1] = False
        choice = torch.tensor([" FPRM".index(c) for c in screens + "R"])
        stats[choice == 2, 8] = .1
        self.obs = Observation((), {"enemy_ids": torch.zeros(n, 1, dtype=torch.long)}, (stats,),
                               (masks, masks, masks), ids, ids, ids, ids, ids, (), ids, {"choice": choice})

    def current(self):
        return tree(lambda t: t[self.i:self.i + 1], self.obs)

    def step(self, move):
        i = self.i
        outcome = self.ends.get(i, 0)
        floor = self.floors[i if outcome else i + 1]
        r = RunResult(self.number, str(self.number), outcome, 0, 80, floor, i + 1, "bad" if outcome == 4 else None)
        self.number += int(r.ended)
        self.i += 1
        return self.current(), [r]

    def play(self, n, waiting=None):
        def network(obs):
            return obs.moves[2].float().log(), obs.player[0][:, 0]

        with patch("sts2rl.run_training.STEPS", n):
            return play_batch(network, self, self.current(), "cpu", waiting)[:3]


class PieceTests(unittest.TestCase):
    def example(self, outcome, forced=()):
        return Script("MFPRMF", [15, 16, 16, 16, 16, 17], [.5, .4, .5, .6, .7, .8],
                      {5: outcome}, forced).play(6)

    def test_both_chains_and_targets(self):
        # The first fight sees the map guess .7 through the reward guess .6.
        # The earlier map and the card reward also see the second fight's result.
        for outcome in (1, 2, 3):
            with self.subTest(outcome=outcome):
                moves, ended, after = self.example(outcome)
                won = outcome == 1
                self.assertEqual(moves.fight.tolist(), [False, True, True, False, False, True])
                self.assertEqual(moves.on_map.tolist(), [True, False, False, False, True, False])
                torch.testing.assert_close(moves.reward, torch.tensor([.02, 0, 0, 0, .02, float(won)]))
                batch, waiting = split_pieces(moves, ended, after)
                self.assertEqual((len(batch.piece.unique()), len(waiting.picked)), (1, 0))
                if won:
                    credits = [.5038, .28525, .195, .404, .32, .2]
                    targets = [1.0038, .68525, .695, 1.004, 1.02, 1.]
                else:
                    credits = [-.3987, .28525, .195, -.546, -.68, -.8]
                    targets = [.1013, .68525, .695, .054, .02, 0.]
                torch.testing.assert_close(batch.credits, torch.tensor(credits))
                torch.testing.assert_close(batch.targets, torch.tensor(targets))

    def test_error_drops_the_run(self):
        batch, waiting = split_pieces(*self.example(4))
        self.assertEqual((len(batch.picked), len(waiting.picked)), (0, 0))

    def test_forced_moves_still_pass_credit_back(self):
        batch, _ = split_pieces(*self.example(1, forced=[2, 3]))
        self.assertEqual(batch.obs.source.tolist(), [0, 1, 4, 5])
        torch.testing.assert_close(batch.credits, torch.tensor([.5038, .28525, .32, .2]))

    def test_pick_with_enemies_but_no_round_and_pick_outside_combat(self):
        sim = Script("PP", [1, 1], [0., 0.], {})
        sim.obs.player[0][:, 8] = 0
        sim.obs.enemies["enemy_ids"][0, 0] = 2
        self.assertEqual(in_fight(sim.obs, sim.run_vocab["choice"]).tolist(), [True, False, False])

    def test_automatic_travel_separates_fights(self):
        credit = piece_credit([0, .02, 1], [.3, .4, .5], [True, False, True],
                              [False] * 3, [16, 16, 17], 0)
        torch.testing.assert_close(torch.tensor(credit), torch.tensor([.214, .62, .5]))

    def test_map_at_batch_edge_and_inside_next_piece(self):
        sim = Script("F" * 64 + "M" + "F" * 63 + "RMF", [2] * 65 + [3] * 65 + [4],
                     [0.] * 64 + [.7] + [0.] * 64 + [.4, 0.], {130: 2})
        first, waiting = split_pieces(*sim.play(64))
        self.assertEqual((len(first.piece.unique()), len(waiting.picked)), (1, 0))
        self.assertAlmostEqual(first.targets[-1].item(), .7)
        empty, waiting = split_pieces(*sim.play(64, waiting))
        self.assertEqual((len(empty.piece.unique()), len(waiting.picked), len(empty.picked)), (0, 64, 0))
        last, waiting = split_pieces(*sim.play(3, waiting))
        self.assertEqual((len(last.piece.unique()), len(waiting.picked)), (2, 0))
        self.assertAlmostEqual(last.targets[-3].item(), .4)
        self.assertEqual(first.obs.source.tolist() + last.obs.source.tolist(), list(range(131)))

    def test_recycled_slot(self):
        sim = Script("MFMF", [1, 2, 1, 2], [0.] * 4, {1: 2, 3: 1})
        batch, _ = split_pieces(*sim.play(4))
        self.assertEqual(len(batch.piece.unique()), 2)
        torch.testing.assert_close(batch.targets, torch.tensor([.02, 0, 1.02, 1]))

    def test_standardize_separately_even_with_empty_or_singleton_groups(self):
        values = torch.tensor([2., 4., -10., -6.])
        groups = torch.tensor([True, True, False, False])
        torch.testing.assert_close(standardize(values, groups), torch.tensor([-1., 1., -1., 1.]))
        self.assertEqual(standardize(values[:1], groups[:1]).tolist(), [0.])


class Table(nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = nn.Embedding(4, 2)
        self.value = nn.Embedding(4, 1)
        nn.init.zeros_(self.scores.weight)

    def forward(self, obs):
        return self.scores(obs.source), self.value(obs.source).squeeze(1)


class LearnTests(unittest.TestCase):
    def test_two_passes_include_the_last_partial_minibatch(self):
        net = Table()
        optimizer = torch.optim.SGD(net.parameters(), lr=.001)
        obs = Script("FFF", [1] * 3, [0.] * 3, {}).obs
        n = 2049
        obs = tree(lambda x: x[torch.arange(n) % 4], obs)
        batch = Batch(obs, torch.zeros(n, dtype=torch.long), torch.full((n,), .5),
                      torch.ones(n, dtype=torch.bool), torch.arange(n) // 100, torch.ones(n), torch.ones(n))
        sizes = []
        net.register_forward_hook(lambda _, args, result: sizes.append(len(args[0].source)))
        stats = learn(net, optimizer, batch, "cpu", False)
        self.assertEqual(sizes, [2048, 1, 2048, 1])
        self.assertEqual((stats["learned"], stats["pieces"]), (n, 21))

    def test_positive_credit_and_entropy_weights(self):
        net = Table()
        optimizer = torch.optim.SGD(net.parameters(), lr=.1)
        obs = Script("FFF", [1] * 3, [0.] * 3, {}).obs
        batch = Batch(obs, torch.zeros(4, dtype=torch.long), torch.full((4,), .5),
                      torch.tensor([True, True, False, False]), torch.arange(4),
                      torch.tensor([1., -1., 1., -1.]), torch.ones(4))
        with patch("sts2rl.run_training.total_loss", wraps=total_loss) as loss:
            stats = learn(net, optimizer, batch, "cpu", False)
        self.assertAlmostEqual(loss.call_args_list[0].args[2].item(), 3 * math.log(2), places=6)
        self.assertEqual(stats["steps"], 2)
        self.assertEqual((net(obs)[0].softmax(1)[:, 0] > .5).tolist(), [True, False, True, False])
        batch.chance.fill_(.1)
        self.assertEqual(learn(net, optimizer, batch, "cpu", False)["steps"], 0)


@unittest.skipUnless(BENCH.is_file() and CHECKPOINT.is_file(), "Requires Sts2Bench and the fight checkpoint")
class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.done = dict(seed=30, moves=128, batches=1, updates=1, pieces=2, runs=2)
        with RunSim(training_seeds(cls.done), slots=2, max_decisions=1) as sim:
            cls.sim = sim
            cls.obs = sim.reset()
            cls.first = sim.current_seeds
            sim.step(cls.obs.moves[2].long().argmax(1))
            cls.second = sim.current_seeds

    def test_copy_all_policy_weights_and_nothing_else(self):
        sim = self.sim
        net = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters))
        before = {k: v.clone() for k, v in net.state_dict().items()}
        fight = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["network"]
        copy_fight_weights(net, sim)
        for key, value in net.state_dict().items():
            if key == "zone.weight":
                expected = fight[key][[0, 1, 2, 2]]
            elif key.startswith("value.") or key not in fight:
                expected = before[key]
            else:
                expected = fight[key]
            self.assertTrue(torch.equal(value, expected), key)
        with patch.object(sim, "card_vocab", {}), self.assertRaisesRegex(RuntimeError, "vocabularies"):
            copy_fight_weights(net, sim)
        net.unexpected = nn.Linear(2, 2)
        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            copy_fight_weights(net, sim)

    def test_warmup_and_resume(self):
        net, opt, vocabs = start(self.sim, None, "cpu", .001)
        before = {k: v.clone() for k, v in net.state_dict().items()}
        chances = net(self.obs)[0].softmax(1).detach()
        old, picked = chances.max(1)
        batch = Batch(self.obs, picked, old, torch.zeros(2, dtype=torch.bool), torch.arange(2),
                      torch.tensor([-1., 1.]), torch.ones(2))
        self.assertEqual(learn(net, opt, batch, "cpu", True)["steps"], 2)
        changed = {k for k, v in net.state_dict().items() if not torch.equal(before[k], v)}
        self.assertTrue(changed)
        self.assertTrue(all(k.startswith("value.") for k in changed))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            save(path, net, opt, vocabs, self.done, "cpu")
            expected = torch.rand(4)
            saved = torch.load(path, map_location="cpu", weights_only=True)
        resumed, optimizer, _ = start(self.sim, saved, "cpu", .001)
        self.assertTrue(torch.equal(expected, torch.rand(4)))
        self.assertTrue(all(torch.equal(v, resumed.state_dict()[k]) for k, v in net.state_dict().items()))
        self.assertEqual(len(optimizer.state), len(opt.state))
        self.assertEqual(saved["done"], self.done)
        self.assertEqual(self.first + self.second, [f"train-{i}" for i in range(30, 34)])
        seeds = training_seeds(saved["done"])
        self.assertEqual([next(seeds), next(seeds)], ["train-34", "train-35"])


class EvaluationTests(unittest.TestCase):
    def test_errors_do_not_count_as_losses(self):
        runs = [Run("a", "A", 40, floor=17, won=True), Run("b", "B", floor=7, cutoff="choices"),
                Run("c", "B", floor=2, error="bad")]
        row = summary(runs)
        self.assertEqual((row["runs"], row["errors"], row["stalled"]), (2, 1, 1))
        self.assertEqual((row["clear_rate"], row["reached"], row["floor"], row["boss_hp"]), (.5, .5, 12, 40))
        self.assertEqual(row["bosses"]["A"], dict(assigned=1, reached=1, wins=1))

    def test_rules_line_uses_exactly_the_evaluation_seeds(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            path = folder / "tune-chosen.json"
            seeds = ["tune-0", "tune-1"]
            self.assertIsNone(rules_rate(seeds, path))
            path.write_text(json.dumps(dict(runs=[dict(seed=f"tune-{i}", won=i == 0, error=None)
                                                  for i in (2, 0, 1)])))
            tune = dict(first=seeds[0], last=seeds[1], rules=rules_rate(seeds, path))
            self.assertEqual(tune["rules"], .5)
            write_page(folder, "training", 0, 60, tune=tune)
            page = (folder / "progress.html").read_text()
            data = json.loads(page.split("const D = ", 1)[1].split(";\n", 1)[0])
            self.assertEqual(data["tune"], tune)


if __name__ == "__main__":
    unittest.main()
