"""The full-run network on real choices from the local server."""
from dataclasses import replace
import unittest

import torch

from sts2rl.model import RunNet
from sts2rl.sim import BENCH, RunSim


@unittest.skipUnless(BENCH.is_file(), "Build Sts2Bench with bash scripts/setup_sim.sh")
class RunNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Keep one observation of every common kind of choice from random runs."""
        torch.manual_seed(0)
        cls.seen = {}
        with RunSim((f"net-{i}" for i in range(10**6)), slots=32) as sim:
            cls.net = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters))
            names = list(sim.run_vocab["choice"])
            wanted = set(names[1:]) - {"other_reward"}
            obs = sim.reset()
            for _ in range(3000):
                for row, kind in enumerate(obs.run["choice"].tolist()):
                    cls.seen.setdefault(names[kind], (obs, row))
                if wanted <= set(cls.seen):
                    break
                moves = torch.multinomial(obs.moves[2].float(), 1).squeeze(1)
                obs, _ = sim.step(moves)
        assert wanted <= set(cls.seen), wanted - set(cls.seen)

    def test_every_kind_of_choice_gets_a_score_per_legal_move(self):
        for kind, (obs, row) in self.seen.items():
            with self.subTest(kind):
                scores, guesses = self.net(obs)
                mask = obs.moves[2]
                self.assertEqual(scores.shape, mask.shape)
                self.assertEqual(guesses.shape, (32,))
                self.assertGreater(mask[row].sum().item(), 1)
                self.assertTrue(scores[mask].isfinite().all())
                self.assertTrue((scores[~mask] == float("-inf")).all())

    def changed(self, kind, field, col, value):
        """How much the scores move when one input of this choice changes."""
        obs, row = self.seen[kind]
        other = obs.run[field].clone()
        other[(row, *col)] = value
        mask = obs.moves[2][row]
        with torch.no_grad():
            before = self.net(obs)[0][row][mask]
            after = self.net(replace(obs, run=obs.run | {field: other}))[0][row][mask]
        return (before - after).abs().max().item()

    def test_the_network_reads_what_only_a_run_has(self):
        for kind, field, col, value in [
                ("fight", "relic_ids", (0,), 9), ("fight", "potion_ids", (0,), 9),
                ("fight", "boss", (), 1), ("map", "room_types", (0,), 7),
                ("map", "room_ahead", (0, 1, 1), 9), ("shop", "card_prices", (0,), 300),
                ("event", "option_keys", (0,), 5), ("event", "event", (), 5)]:
            with self.subTest(field):
                self.assertGreater(self.changed(kind, field, col, value), 1e-6)

    def test_every_new_part_can_learn(self):
        self.net.zero_grad()
        for obs, _ in self.seen.values():
            scores, guesses = self.net(obs)
            (scores[obs.moves[2]].square().sum() + guesses.square().sum()).backward()
        for name in ("relics", "potions", "rooms", "options", "situation"):
            for part, weight in getattr(self.net, name).named_parameters():
                with self.subTest(f"{name}.{part}"):
                    self.assertTrue(weight.grad.isfinite().all())
                    self.assertGreater(weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.net.offers.price.weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.net.zone.weight.grad[3].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
