"""Compare the collector with the single-process rollout."""
import multiprocessing
from pathlib import Path
import tempfile
import unittest

import torch

from sts2rl.collect import State, pack, rollout, training_seeds, unpack
from sts2rl.run_stats import EliteFights
from sts2rl.run_training import play_batch, split_pieces
from tests.test_train_runs import Script


def network(obs):
    return obs.moves[2].float().log() + torch.tensor([.2, -.3]), obs.player[0][:, 0]


def games():
    screens = "MFPR" * 16 + "FFRM" + "F" * 60
    return Script(screens, [1] * 67 + [2] * 61, [i / 128 for i in range(128)],
                  {4: 2, 87: 1, 100: 3, 127: 2}, forced=[1, 60, 65, 122])


class CollectorTests(unittest.TestCase):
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
