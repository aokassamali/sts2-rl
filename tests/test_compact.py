"""Compare compact updates with padded decisions from the same A10 games."""
from copy import deepcopy
from itertools import count
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from sts2rl.collect import Finished, pack, unpack
from sts2rl.model import RunNet
from sts2rl.run_training import Batch, forward, in_fight, learn
from sts2rl.sim import BENCH, RunSim
from train_combat import tree
from train_many import take_batches


@unittest.skipUnless(BENCH.is_file(), "Requires Sts2Bench")
class CompactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(31)
        frames, picks = [], []
        seeds = (f"compact-{i}" for i in count())
        with RunSim(seeds, slots=8, acts=3, ascension=10) as sim:
            kinds = sim.run_vocab["choice"]
            cls.net = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters))
            obs = sim.reset()
            for _ in range(75):
                frames.append(obs)
                # Prefer move 1 so the games advance through fights and into the shop and rest site.
                mask = obs.moves[2]
                picked = torch.where(mask[:, 1], 1, mask.long().argmax(1))
                picks.append(picked)
                obs, _ = sim.step(picked)

        obs = tree(lambda *ts: torch.cat(ts), *frames)
        keep = obs.moves[2].sum(1) > 1
        cls.sizes = keep.reshape(3, -1).sum(1).tolist()
        obs = tree(lambda t: t[keep], obs)
        cls.choices = {k for k, code in kinds.items() if (obs.run["choice"] == code).any()}
        picked = torch.cat(picks)[keep]
        with torch.no_grad():
            cls.scores, cls.guesses = forward(cls.net, obs, "cpu")
            chance = cls.scores.softmax(1).gather(1, picked[:, None]).squeeze(1)
        n = len(picked)
        credits = torch.randn(n)
        cls.batch = Batch(obs, picked, chance, in_fight(obs, kinds), torch.arange(n), credits, cls.guesses + credits)
        cls.ages = torch.arange(n) % 7

    def compact(self, ages):
        parts, widths = [], []
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "batch.pt"
            for rows in torch.arange(len(ages)).split(self.sizes):
                batch = self.batch.rows(rows)._replace(piece=torch.arange(len(rows)))
                pack(Finished(batch, 10 - ages[rows]), path)
                self.assertLess(path.stat().st_size, 8000 * len(rows))
                finished = unpack(path)
                blocks = finished.batch.obs.blocks
                self.assertEqual(set(blocks), {True, False})
                widths.append(tuple(blocks[k].cards[0].shape[1] for k in (True, False)))
                parts.append((0, finished, dict(ended=0, errors=0, waiting=0, elites_beaten=0)))
        for group in zip(*widths):
            self.assertGreater(len(set(group)), 1)
        items = iter(parts)
        return take_batches(lambda: next(items), int((ages <= 6).sum()), 10, [0])

    @torch.no_grad()
    def test_shuffled_scores_masks_and_values(self):
        self.assertTrue({"fight", "card_reward", "shop", "rest", "event", "map"} <= self.choices)
        data, ages, counts = self.compact(self.ages)
        self.assertGreater(counts["eligible"], 400)
        self.assertLess(data.bytes_per_decision, 8000)
        torch.testing.assert_close(ages, self.ages)
        order = torch.randperm(len(ages), generator=torch.Generator().manual_seed(9))
        for rows in order.split(113):
            part = data.rows(rows)
            for field in Batch._fields[1:]:
                torch.testing.assert_close(getattr(part, field), getattr(self.batch, field)[rows])
            with patch("sts2rl.run_training.crop", side_effect=AssertionError("cropped a minibatch")):
                scores, guesses = forward(self.net, part.obs, "cpu")
            mask = self.batch.obs.moves[2][rows]
            self.assertTrue(torch.equal(scores.isfinite(), mask[:, :scores.shape[1]]))
            self.assertFalse(mask[:, scores.shape[1]:].any())
            torch.testing.assert_close(scores, self.scores[rows], atol=1e-5, rtol=0)
            torch.testing.assert_close(guesses, self.guesses[rows], atol=1e-5, rtol=0)

    @torch.no_grad()
    def test_age_cut_and_single_group_minibatches(self):
        ages = self.ages.clone()
        ages[::3] = 7
        data, kept, counts = self.compact(ages)
        rows = (ages <= 6).nonzero().flatten()
        self.assertEqual(counts["dropped"], len(ages) - len(rows))
        torch.testing.assert_close(kept, ages[rows])
        for kind in (True, False):
            indices = (data.fight == kind).nonzero().flatten().flip(0)
            part = data.rows(indices)
            self.assertEqual(list(part.obs.blocks), [kind])
            scores, guesses = forward(self.net, part.obs, "cpu")
            expected = rows[indices]
            torch.testing.assert_close(part.piece, expected)
            torch.testing.assert_close(scores, self.scores[expected, :scores.shape[1]], atol=1e-5, rtol=0)
            torch.testing.assert_close(guesses, self.guesses[expected], atol=1e-5, rtol=0)

    def test_learn_matches_one_padded_minibatch(self):
        def train(batch):
            net = deepcopy(self.net)
            optimizer = torch.optim.Adam(net.parameters(), lr=.0001)
            torch.manual_seed(42)
            return learn(net, optimizer, batch, "cpu", False, minibatch=len(self.ages))

        data, _, _ = self.compact(self.ages)
        padded, compact = train(self.batch), train(data)
        self.assertEqual((padded["steps"], compact["steps"]), (2, 2))
        for key in ("kl", "value_loss", "fight_entropy", "outside_entropy"):
            self.assertAlmostEqual(padded[key], compact[key], delta=1e-5, msg=key)
