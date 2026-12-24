"""Run rollouts, credit and training."""
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from score_runs import FullRun, Run
from sts2rl.agents.baseline import ELITES
from sts2rl.agents.fight_net import CHECKPOINT, copy_fight_weights
from sts2rl.loss import total_loss
from sts2rl.model import RunNet
from sts2rl.progress import write_page
from sts2rl.reward import LOSS_REWARD, run_reward
from sts2rl.run_stats import LATER_ELITES, EliteFights, EvaluationStats
from sts2rl.run_training import Batch, in_fight, learn, piece_credit, play_batch, split_pieces, standardize
from sts2rl.sim import BENCH, Observation, RunResult, RunSim
from train_combat import tree
from train_runs import main, rules_rate, save, start, summary, training_seeds, upgrade_log


class Script:
    """One slot. Each letter is a screen, and ends maps move numbers to outcomes."""
    ascension = 0
    run_vocab = {"choice": dict(fight=1, card_pick=2, card_reward=3, map=4, rest=5),
                 "room_type": {"elite": 3, "boss": 7}, "option_kind": {"heal": 1}}
    enemy_vocab = {"enemy": {"MONSTER." + e: i for i, e in enumerate(ELITES + LATER_ELITES, 2)}}

    def __init__(self, screens, floors, guesses, ends, forced=(), beaten=None, steps=None, losses=None):
        self.i = self.number = 0
        self.ends = ends
        self.bosses = [0]
        self.beaten = beaten
        self.steps = steps
        self.losses = losses or {}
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

    @property
    def current_seeds(self):
        return [str(self.number)]

    def step(self, move):
        i = self.i
        outcome = self.ends.get(i, 0)
        floor = self.floors[i if outcome else i + 1]
        beaten = self.beaten[i] if self.beaten is not None else int(outcome == 1)
        lost, share = self.losses.get(i, (0, 0.))
        r = RunResult(self.number, str(self.number), outcome, 0, 80, floor, i + 1, "bad" if outcome == 4 else None,
                      bosses_beaten=beaten, boss_step=beaten if self.steps is None else self.steps[i],
                      boss_lost=lost, boss_share=share)
        self.number += int(r.ended)
        self.i += 1
        return self.current(), [r]

    def play(self, n, waiting=None, elites=None):
        def network(obs):
            return obs.moves[2].float().log(), obs.player[0][:, 0]

        with patch("sts2rl.run_training.STEPS", n):
            return play_batch(network, self, self.current(), "cpu", self.bosses, waiting, elites)[:3]


class BossTests(unittest.TestCase):
    def test_restart_pays_only_new_floors_and_the_next_boss(self):
        # Full game, restart at the Act 2 rest site, then another full game in this slot.
        sim = Script("FRMFFRF", [6, 32, 32, 33, 33, 33, 17], [0.] * 7, {0: 2, 5: 2, 6: 1},
                     beaten=[0, 1, 1, 1, 2, 2, 1])
        step = sim.step

        def restarted(move):
            obs, (r,) = step(move)
            if r.number == 1:
                r = r._replace(start=42, bosses_at_start=1, boss_step_at_start=1)
            return obs, [r]

        with patch.object(sim, "step", restarted):
            moves, _, _ = sim.play(7)
        torch.testing.assert_close(moves.reward, torch.tensor([0., 0., .02, 0., 1., 0., .2]))

    def test_last_move_of_update_then_reward_heal_and_death_in_act_two(self):
        sim = Script("F" * 64 + "RRMF", [17] * 65 + [18, 18, 19], [0.] * 68, {67: 2},
                     beaten=[0] * 63 + [1] * 5)
        moves, ended, after = sim.play(64)
        self.assertEqual(moves.reward.nonzero().flatten().tolist(), [63])
        self.assertAlmostEqual(moves.reward[63].item(), .2)
        batch, waiting = split_pieces(moves, ended, after)
        self.assertEqual(len(batch.picked), 0)
        moves, ended, after = sim.play(4, waiting)
        torch.testing.assert_close(moves.reward[63:], torch.tensor([.2, .02, 0, .02, 0]))
        batch, waiting = split_pieces(moves, ended, after)
        self.assertEqual((len(batch.picked), len(waiting.picked)), (68, 0))
        self.assertAlmostEqual(batch.targets[63].item(), .219, places=6)

    def test_three_bosses_and_a_recycled_slot(self):
        sim = Script("MFRMFRMFF", [1, 17, 17, 18, 33, 34, 34, 48, 17], [0.] * 9, {7: 1, 8: 2},
                     beaten=[0, 1, 1, 1, 2, 2, 2, 3, 1], steps=[0, 1, 1, 1, 2, 2, 2, 4, 1])
        moves, _, _ = sim.play(9)
        torch.testing.assert_close(moves.reward, torch.tensor([.32, .2, .02, .3, 1.02, 0, .28, 5., .2]))
        self.assertAlmostEqual(moves.reward[:8].sum().item(), .2 + 1 + 5 + 47 * .02, places=5)

    def test_both_final_bosses_paid_once_on_the_killing_move(self):
        sim = Script("FRFRFMFF", [17, 17, 33, 33, 48, 48, 49, 49], [0.] * 8, {7: 1},
                     beaten=[1, 1, 2, 2, 2, 2, 2, 3], steps=[1, 1, 2, 2, 3, 3, 3, 4])
        first, _, _ = sim.play(5)
        last, _, _ = sim.play(3)
        torch.testing.assert_close(first.reward, torch.tensor([.2, .32, 1., .30, 2.]))
        torch.testing.assert_close(last.reward, torch.tensor([.02, 0., 5.]))

    def test_restart_from_second_final_boss(self):
        sim = Script("MFF", [48, 49, 49], [0.] * 3, {2: 1}, beaten=[2, 2, 3], steps=[3, 3, 4])
        step = sim.step

        def restarted(move):
            obs, (r,) = step(move)
            return obs, [r._replace(start=42, bosses_at_start=2, boss_step_at_start=3)]

        with patch.object(sim, "step", restarted):
            moves, _, _ = sim.play(3)
        torch.testing.assert_close(moves.reward, torch.tensor([.02, 0., 5.]))

    def test_only_terminal_boss_deaths_pay_for_damage(self):
        for boss in range(5):
            with self.subTest(boss=boss):
                sim = Script("FFF", [17, 17, 9], [0.] * 3, {1: 2, 2: 2},
                             losses={1: (boss, .625)} if boss else {})
                moves, _, _ = sim.play(3)
                torch.testing.assert_close(moves.reward, torch.tensor([0., LOSS_REWARD[boss] * .625, 0.]))

    def test_act_one_matches_the_won_flag(self):
        sim = Script("MFMF", [16, 17, 16, 17], [0.] * 4, {1: 1, 3: 2})
        moves, _, _ = sim.play(4)
        expected = [run_reward(floors, win, 0, 0) for floors, win in [(1, False), (0, True), (1, False), (0, False)]]
        self.assertTrue(torch.equal(moves.reward, torch.tensor(expected)))


class EliteTests(unittest.TestCase):
    def test_helpers_and_pick_keep_fight_open(self):
        sim = Script("FFPFFRRM", [6] * 8, [0.] * 8, {7: 2})
        sim.obs.enemies["enemy_ids"][:5, 0] = torch.tensor([2, 2, 0, 20, 20])
        elites = EliteFights(sim, .25)
        moves, ended, _ = sim.play(8, elites=elites)
        self.assertEqual(moves.reward.tolist(), [0, 0, 0, 0, .25, 0, 0, 0])
        self.assertEqual(elites.fought["0"], 1)
        self.assertEqual(elites.finish(ended), 1)

    def test_wrigglers_follow_phrog_or_start_an_event_fight(self):
        sim = Script("FFRFR", [6, 6, 6, 7, 7], [0.] * 5, {4: 2})
        ids = sim.enemy_vocab["enemy"]
        sim.obs.enemies["enemy_ids"][0, 0] = ids["MONSTER.PHROG_PARASITE"]
        sim.obs.enemies["enemy_ids"][[1, 3], 0] = ids["MONSTER.WRIGGLER"]
        elites = EliteFights(sim, .25, acts=3)
        moves, _, _ = sim.play(5, elites=elites)
        torch.testing.assert_close(moves.reward, torch.tensor([0., .25, .02, 0., 0.]))
        self.assertEqual(elites.fought["0"], 1)

    def test_pick_can_reveal_and_finish_the_elite(self):
        sim = Script("FPPR", [8] * 4, [0.] * 4, {3: 2})
        sim.obs.player[0][:, 8] = 0
        sim.obs.enemies["enemy_ids"][1, 0] = 2
        moves, _, _ = sim.play(4, elites=EliteFights(sim, .25))
        self.assertEqual(moves.reward.tolist(), [0, .25, 0, 0])

    def test_elite_spans_updates_and_win_on_last_step_is_not_repeated(self):
        sim = Script("F" * 65 + "RR", [8] * 67, [0.] * 67, {66: 2})
        sim.obs.enemies["enemy_ids"][0, 0] = 2
        elites = EliteFights(sim, .25)
        _, waiting = split_pieces(*sim.play(64, elites=elites))
        self.assertEqual(waiting.reward.sum(), 0)
        moves, ended, _ = sim.play(1, waiting, elites)
        self.assertEqual(moves.reward[-1], .25)
        self.assertIsNone(elites.finish(ended))
        moves, ended, _ = sim.play(2, moves, elites)
        self.assertEqual(moves.reward.sum(), .25)
        self.assertEqual(elites.finish(ended), 1)

    def test_automatic_travel_directly_to_another_elite(self):
        sim = Script("FFR", [7, 8, 8], [0.] * 3, {2: 2})
        sim.obs.enemies["enemy_ids"][:2, 0] = 2
        elites = EliteFights(sim, .25)
        moves, ended, _ = sim.play(3, elites=elites)
        torch.testing.assert_close(moves.reward, torch.tensor([.27, .25, 0.]))
        self.assertEqual(elites.finish(ended), 2)

    def test_ending_the_run_is_not_leaving_the_fight(self):
        for outcome in (1, 2, 3, 4):
            with self.subTest(outcome=outcome):
                sim = Script("FFR", [8, 1, 1], [0.] * 3, {0: outcome, 2: 2})
                sim.obs.enemies["enemy_ids"][0, 0] = 2
                elites = EliteFights(sim, .25)
                moves, ended, _ = sim.play(3, elites=elites)
                torch.testing.assert_close(moves.reward, torch.tensor([run_reward(0, outcome == 1, 0, 0), 0, 0]))
                self.assertEqual(elites.finish(ended), 0)
                self.assertFalse(elites.active)

    def test_zero_preserves_moves_rewards_and_credit(self):
        def play(track):
            torch.manual_seed(19)
            sim = Script("MFPRF", [6, 7, 7, 7, 8], [.1] * 5, {4: 2})
            sim.obs.enemies["enemy_ids"][1, 0] = 2
            moves, ended, after = sim.play(5, elites=EliteFights(sim) if track else None)
            batch, _ = split_pieces(moves, ended, after)
            return moves.picked, moves.reward, batch.credits, batch.targets

        for before, after in zip(play(False), play(True)):
            self.assertTrue(torch.equal(before, after))


class PieceTests(unittest.TestCase):
    def setUp(self):
        # The numbers below were worked out by hand with a win worth 1.
        fixed = patch.dict("sts2rl.reward.BOSS_REWARD", {1: 1})
        fixed.start()
        self.addCleanup(fixed.stop)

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
        self.outside_value = self.value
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

    def test_resume_requires_the_same_acts_even_with_start(self):
        with tempfile.TemporaryDirectory() as folder:
            for saved in ({"acts": 3}, {"network": {}}):
                torch.save(saved, Path(folder) / "checkpoint.pt")
                args = ["train_runs.py", folder, "--acts", "2", "--start", "unused.pt"]
                with patch("sys.argv", args), patch("sys.stderr", new_callable=io.StringIO) as err:
                    with self.assertRaises(SystemExit):
                        main()
                    self.assertIn(f"Checkpoint requires --acts {saved.get('acts', 1)}", err.getvalue())

    def test_transfer_by_name_and_fresh_rows(self):
        net, opt, vocabs = start(self.sim, None, "cpu", .001)
        with tempfile.TemporaryDirectory() as folder, RunSim(["tune-0"], slots=1, acts=3) as sim:
            path = Path(folder) / "act-one.pt"
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(1.)
            save(path, net, opt, vocabs, self.done, "cpu")
            torch.manual_seed(42)
            fresh = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters)).state_dict()
            torch.manual_seed(42)
            new, opt, full_vocab = start(sim, None, "cpu", .002, path)
            self.assertFalse(opt.state)
            old = net.state_dict()
            for name, v in new.state_dict().items():
                if name == "situation.boss.weight":
                    n = len(old[name])
                    self.assertTrue(torch.equal(v[:n], old[name]))
                    self.assertTrue(torch.equal(v[n:], fresh[name][n:]))
                else:
                    expected = fresh[name] if name.startswith(("value.", "outside_value.")) else old[name]
                    self.assertTrue(torch.equal(v, expected), name)

            for key in ("encounters", "run"):
                wrong = list(reversed(vocabs[key])) if key == "encounters" else {}
                save(path, net, opt, vocabs | {key: wrong}, self.done, "cpu")
                with self.assertRaisesRegex(RuntimeError, "vocabularies"):
                    start(sim, None, "cpu", .002, path)

            save(path, new, opt, full_vocab, self.done, "cpu", acts=3)
            saved = torch.load(path, weights_only=True)
            self.assertEqual(saved["acts"], 3)
            restored, _, _ = start(sim, saved, "cpu", .002, path.with_name("absent.pt"))
            for k, v in restored.state_dict().items():
                self.assertTrue(torch.equal(v, new.state_dict()[k]))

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
        self.assertTrue(all(k.startswith(("value.", "outside_value.")) for k in changed))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            save(path, net, opt, vocabs, self.done, "cpu")
            expected = torch.rand(4)
            saved = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(saved.pop("acts"), 1)
        resumed, optimizer, _ = start(self.sim, saved, "cpu", .001)
        self.assertTrue(torch.equal(expected, torch.rand(4)))
        self.assertTrue(all(torch.equal(v, resumed.state_dict()[k]) for k, v in net.state_dict().items()))
        self.assertEqual(len(optimizer.state), len(opt.state))
        self.assertEqual(saved["done"], self.done)
        self.assertEqual(self.first + self.second, [f"train-{i}" for i in range(30, 34)])
        seeds = training_seeds(saved["done"])
        self.assertEqual([next(seeds), next(seeds)], ["train-34", "train-35"])


class AscensionTests(unittest.TestCase):
    @unittest.skipUnless(BENCH.is_file(), "Requires Sts2Bench")
    def test_start_resets_only_the_ascension_column_when_changing_levels(self):
        with tempfile.TemporaryDirectory() as folder, RunSim([], slots=1, ascension=10) as sim:
            path = Path(folder) / "start.pt"
            net = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters))
            vocabs = dict(cards=sim.card_vocab, enemies=sim.enemy_vocab, run=sim.run_vocab, encounters=sim.encounters)
            save(path, net, torch.optim.Adam(net.parameters()), vocabs, {}, "cpu", ascension=10)
            saved = torch.load(path, weights_only=True)
            self.assertEqual(saved.pop("ascension"), 10)
            for source in ({"ascension": 10}, {"ascension": 5}, {}):
                torch.save(saved | source, path)
                with self.subTest(source=source), patch("sys.stdout", new_callable=io.StringIO) as log:
                    new, _, _ = start(sim, None, "cpu", .001, path)
                    expected = net.player.project.weight.detach().clone()
                    changed = source.get("ascension", 0) != 10
                    if changed:
                        expected[:, 9] = 0
                    self.assertTrue(torch.equal(new.player.project.weight, expected))
                    self.assertEqual("Zeroed" in log.getvalue(), changed)

    def test_resume_rejects_different_ascension(self):
        with tempfile.TemporaryDirectory() as folder:
            for saved, target in [({"ascension": 10}, 0), ({"network": {}}, 10)]:
                torch.save(saved, Path(folder) / "checkpoint.pt")
                args = ["train_runs.py", folder, "--ascension", str(target), "--start", "unused.pt"]
                with patch("sys.argv", args), patch("sys.stderr", new_callable=io.StringIO) as err:
                    with self.assertRaises(SystemExit):
                        main()
                    self.assertIn(f"Checkpoint requires --ascension {saved.get('ascension', 0)}", err.getvalue())


class EvaluationTests(unittest.TestCase):
    def test_offers_count_screens_and_rests_use_the_selected_option(self):
        sim = Script("MMMMM", [6] * 5, [0.] * 5, {})
        obs = sim.obs
        obs.cards = (torch.zeros(6, 2),)
        obs.run["choice"] = torch.tensor([4, 4, 4, 5, 5, 4])
        obs.run["potion_ids"] = torch.zeros(6, 8)
        obs.run["act"] = torch.ones(6, dtype=torch.long)
        obs.run["room_types"] = torch.tensor([[3, 3], [3, 1], [1, 2], [3, 3], [3, 3], [3, 1]])
        obs.run["option_kinds"] = torch.tensor([[2, 1]] * 6)
        pos = torch.tensor([[0, p] for p in (16, 16, 15, 18, 1, 15)])
        obs.moves = (pos, *obs.moves[1:])
        stats = EvaluationStats(sim)
        stats.record(obs, list("abcdef"), torch.ones(6, dtype=torch.long), torch.zeros(6, dtype=torch.bool))
        row = stats.summary([Run(s) for s in "abcde"] + [Run("f", error="bad")])
        self.assertEqual((row["map_choices"], row["elite_offers"], row["elites_taken"]), (3, 2, 1))
        self.assertEqual((row["elite_offer_rate"], row["elite_take_rate"]), (2/3, .5))
        self.assertEqual((row["rest_sites"], row["heals"], row["heal_rate"]), (2, 1, .5))
        stats.record(obs, [None] * 4 + ["d", None], torch.ones(6, dtype=torch.long), torch.zeros(6, dtype=torch.bool))
        self.assertEqual(stats.summary([Run("d")])["rest_sites"], 1)
        self.assertIsNone(stats.summary([])["heal_rate"])

    def test_rates_use_all_runs_and_elites_use_only_entries(self):
        sim = Script("FF", [27, 33], [0., 0.], {})
        obs = sim.obs
        obs.cards = (torch.zeros(3, 2),)
        obs.run["act"] = torch.tensor([2, 2, 3])
        obs.run["potion_ids"] = torch.zeros(3, 16)
        obs.run["room_types"] = torch.tensor([[1, 0], [0, 0], [1, 0]])
        obs.enemies["enemy_ids"][0, 0] = sim.enemy_vocab["enemy"]["MONSTER.ENTOMANCER"]
        stats = EvaluationStats(sim, acts=3)
        moves = torch.zeros(3, dtype=torch.long)
        stats.record(obs, ["a", "b", None], moves, torch.tensor([True, True, False]))
        stats.record(obs, ["a", None, None], moves, torch.zeros(3, dtype=torch.bool))
        runs = [FullRun("a", act=3, bosses_beaten=3, won=True), FullRun("b", act=2, bosses_beaten=1),
                FullRun("c", cutoff="choices"), FullRun("d", error="bad")]
        row = summary(runs, stats, 3)
        self.assertEqual((row["win_rate"], row["errors"], row["stalled"]), (1/3, 1, 1))
        self.assertEqual([a["reached"] for a in row["acts"]], [1., 2/3, 1/3])
        self.assertEqual([a["reached_boss"] for a in row["acts"]], [2/3, 2/3, 1/3])
        self.assertEqual([a["clear_rate"] for a in row["acts"]], [2/3, 1/3, 1/3])
        self.assertEqual([a["elites_beaten_per_run"] for a in row["acts"]], [0., .5, 0.])

    def test_reaching_the_first_final_boss_counts(self):
        sim = Script("F", [48], [0.], {})
        sim.ascension = 10
        obs = sim.obs
        obs.cards = (torch.zeros(2, 2),)
        obs.run.update(act=torch.tensor([3, 3]), potion_ids=torch.zeros(2, 2),
                       room_types=torch.tensor([[7], [0]]), room_ahead=torch.zeros(2, 1, 7, 2))
        stats = EvaluationStats(sim, acts=3)
        stats.record(obs, ["a", None], torch.zeros(2, dtype=torch.long), torch.tensor([True, False]))
        row = summary([FullRun("a", act=3, bosses_beaten=2)], stats, 3)["acts"][2]
        self.assertEqual((row["reached_boss"], row["clear_rate"]), (1., 0.))

    def test_old_page_and_appending_to_an_old_log(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            path = folder / "log.csv"
            path.write_text("minutes,moves,fight_entropy,outside_entropy,value_loss,moves_per_second\n1,64,0,,1,4\n")
            (folder / "tests.jsonl").write_text('{"player":"network","minutes":1,"moves":64}\n')

            def page():
                write_page(folder, "training", 60, 120, tune=dict(first="a", last="b", rules=None))
                html = (folder / "progress.html").read_text()
                return json.loads(html.split("const D = ", 1)[1].split(";\n", 1)[0])

            self.assertIsNone(page()["log"][0]["elites_beaten_per_run"])
            upgrade_log(path)
            upgrade_log(path)
            self.assertTrue(path.read_text().endswith("1,64,0,,1,4,,0\n"))
            with path.open("a") as f:
                f.write("2,128,0,,1,4,0.5,0\n")
            self.assertEqual([r["elites_beaten_per_run"] for r in page()["log"]], [None, .5])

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
