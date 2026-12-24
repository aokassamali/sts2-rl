"""Compare the collector with the single-process rollout."""
import multiprocessing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from sts2rl.collect import State, pack, rollout, training_seeds, unpack
from sts2rl.pool import PracticePool
from sts2rl.run_stats import EliteFights
from sts2rl.run_training import play_batch, split_pieces
from sts2rl.sim import SaveAttempt
from tests.test_train_runs import Script


def network(obs):
    return obs.moves[2].float().log() + torch.tensor([.2, -.3]), obs.player[0][:, 0]


def games():
    screens = "MFPR" * 16 + "FFRM" + "F" * 60
    return Script(screens, [1] * 67 + [2] * 61, [i / 128 for i in range(128)],
                  {4: 2, 87: 1, 100: 3, 127: 2}, forced=[1, 60, 65, 122])


class CollectorTests(unittest.TestCase):
    def test_restart_and_full_results_in_one_slot_across_rounds(self):
        sim = Script("FFFRFF", [17, 19, 19, 19, 33, 17], [0.] * 6, {0: 2, 4: 2, 5: 1},
                     beaten=[0, 1, 1, 1, 1, 1])
        sim.obs.run.update(act=torch.tensor([1, 2, 2, 2, 2, 1, 1]),
                           room_types=torch.tensor([[0], [1], [1], [1], [0], [0], [1]]))
        sim.obs.enemies["enemy_ids"][1, 0] = 2
        pool = PracticePool(iter(["1"]), 1)
        pool.step([SaveAttempt(0, "act2_start", 17, 0)], [])
        game = pool(0)
        step = sim.step

        def play(move):
            obs, (r,) = step(move)
            sim.attempts = [SaveAttempt(1, "act2_boss", 0, 0)] if sim.i == 4 else []
            if r.seed == game.seed:
                r = r._replace(start=game.position, bosses_at_start=1, boss_step_at_start=1, act=2)
            return obs, [r]

        state = State(sim.current(), [0], EliteFights(sim, .25, acts=2))
        with patch.object(sim, "step", play), patch("sts2rl.run_training.STEPS", 3):
            _, first, state = rollout(network, sim, state, "cpu", 1, 2, pool)
            self.assertEqual(state.elites.beaten[game.seed], 1)
            _, second, state = rollout(network, sim, state, "cpu", 2, 2, pool)
        for counts in (first, second):
            self.assertEqual((counts["moves"], counts["restart_decisions"]), (3, 2))
            self.assertEqual((counts["decisions_act_1"], counts["decisions_act_2"]), (1, 2))
            self.assertEqual((counts["ended"], counts["ended_act_1"], counts["ended_act_2"]), (1, 1, 0))
            self.assertEqual(counts["elites_beaten"], 0)
        self.assertEqual((first["boss_decisions_act_2"], second["boss_decisions_act_2"]), (0, 1))
        self.assertEqual((first["wins"], second["wins"]), (0, 1))
        self.assertEqual((second["restarts_ended_act2_start"], second["restarts_won_act2_start"]), (1, 1))
        self.assertEqual(second["saves_refused"], 1)
        self.assertFalse(state.elites.beaten or state.elites.fought or state.elites.active)

    def test_boss_counts_exclude_restarts_and_distinguish_a_single_final_boss(self):
        for level in (0, 10):
            with self.subTest(level=level):
                # A win, a full loss to the last boss and a restart loss there.
                prior = 3 if level == 10 else 2
                sim = Script("FFF", [49] * 3, [0.] * 3, {0: 1, 1: 2, 2: 2}, beaten=[3, 2, 2],
                             steps=[4, prior, prior], losses={1: (4, .25), 2: (4, .75)})
                sim.ascension = level
                step = sim.step

                def play(move):
                    obs, (r,) = step(move)
                    if r.number == 2:
                        r = r._replace(start=7, bosses_at_start=2, boss_step_at_start=prior)
                    return obs, [r]

                state = State(sim.current(), [0], EliteFights(sim, acts=3))
                with patch.object(sim, "step", play), patch("sts2rl.run_training.STEPS", 3):
                    _, counts, _ = rollout(network, sim, state, "cpu", 1, 3)
                self.assertEqual(counts["first_final_kills"], 2 if level == 10 else 0)
                self.assertEqual((counts["boss_deaths_4"], counts["boss_share_sum_4"]), (1, .25))
                self.assertEqual(counts["boss_deaths_3"], 0)

    def test_rollout_matches_reference_across_rounds(self):
        sim = games()
        torch.manual_seed(31)
        obs, waiting = sim.current(), None
        elites = EliteFights(sim)
        expected = []
        for _ in range(2):
            moves, ended, after, obs, _ = play_batch(network, sim, obs, "cpu", sim.bosses, waiting, elites)
            batch, waiting = split_pieces(moves, ended, after)
            elites.finish(ended)
            expected.append((batch, waiting))

        sim = games()
        torch.manual_seed(31)
        state = State(sim.current(), [0], EliteFights(sim))
        for version, (batch, waiting) in enumerate(expected, 2):
            finished, counts, state = rollout(network, sim, state, "cpu", version)
            for key in ("picked", "chance", "piece", "credits", "targets", "fight"):
                self.assertTrue(torch.equal(getattr(finished.batch, key), getattr(batch, key)), key)
            self.assertTrue(torch.equal(state.waiting.picked, waiting.picked))
            self.assertTrue(torch.equal(finished.versions, 2 + batch.obs.source // 64))
            self.assertEqual(counts["waiting"], len(waiting.picked))
            self.assertEqual(counts["moves"], 64)
        self.assertEqual((counts["ended"], counts["wins"], counts["stalled"]), (3, 1, 1))
        self.assertEqual(set(finished.versions.tolist()), {2, 3})

    def test_pack_round_trip(self):
        sim = games()
        finished, _, _ = rollout(network, sim, State(sim.current(), [0], EliteFights(sim)), "cpu", 4)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "batch.pt"
            pack(finished, path)
            loaded = unpack(path)
            self.assertFalse(path.exists())
        self.assertTrue(torch.equal(loaded.batch.obs.source, finished.batch.obs.source))
        self.assertTrue(torch.equal(loaded.batch.chance, finished.batch.chance))
        self.assertTrue(torch.equal(loaded.versions, finished.versions))

    def test_reservations_share_one_counter(self):
        counter = multiprocessing.get_context("spawn").Value("q", 11)
        a, b = training_seeds(counter), training_seeds(counter)
        self.assertEqual([next(a), next(b), next(b), next(a)], [f"train-{i}" for i in range(11, 15)])
        self.assertEqual(next(training_seeds(counter)), "train-15")
