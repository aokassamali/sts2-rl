"""The full-run network on real choices from the local server."""
import copy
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
        generator = torch.Generator().manual_seed(0)
        cls.seen = {}
        with RunSim((f"net-{i}" for i in range(10**6)), slots=32) as sim:
            cls.net = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters))
            cls.enchantment_count = len(sim.run_vocab["enchantment"])
            names = list(sim.run_vocab["choice"])
            wanted = set(names[1:]) - {"other_reward"}
            obs = sim.reset()
            for _ in range(3000):
                for row, kind in enumerate(obs.run["choice"].tolist()):
                    cls.seen.setdefault(names[kind], (obs, row))
                if wanted <= set(cls.seen):
                    break
                moves = torch.multinomial(obs.moves[2].float(), 1, generator=generator).squeeze(1)
                obs, _ = sim.step(moves)
        assert wanted <= set(cls.seen), wanted - set(cls.seen)

    def test_uses_the_same_embeddings_for_options_and_picks(self):
        self.assertIs(self.net.situation.key, self.net.options.key)
        self.assertIs(self.net.situation.relic, self.net.relics.relic)
        self.assertEqual(self.net.offers.enchantment.weight.shape, (self.enchantment_count, 64))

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

    def test_fights_and_other_choices_are_answered_by_their_own_heads(self):
        obs, _ = self.seen["fight"]
        fight = (obs.player[0][:, 8] != 0) | obs.enemies["enemy_ids"].any(1)
        self.assertTrue(fight.any() and (~fight).any())
        mask = obs.moves[2]
        for heads, moved in ((("outside_scorer", "outside_value"), ~fight), (("scorer", "value"), fight)):
            with self.subTest(heads), torch.no_grad():
                other = copy.deepcopy(self.net)
                for head in heads:
                    for weights in getattr(other, head).parameters():
                        weights.add_(1.0)
                before, after = self.net(obs), other(obs)
                for old, new in zip(before, after):
                    self.assertTrue(torch.equal(old[~moved], new[~moved]))
                self.assertTrue((before[1][moved] != after[1][moved]).all())
                changed = ((before[0] != after[0]) & mask).any(1)
                self.assertTrue(changed[moved].all())

    def test_a_network_saved_with_one_pair_of_heads_uses_it_everywhere(self):
        saved = {name: weights for name, weights in self.net.state_dict().items()
                 if not name.startswith("outside_")}
        loaded = copy.deepcopy(self.net)
        loaded.load_state_dict(saved)
        for old, new in (("scorer", "outside_scorer"), ("value", "outside_value")):
            for a, b in zip(getattr(loaded, old).parameters(), getattr(loaded, new).parameters()):
                self.assertTrue(torch.equal(a, b))
        obs, _ = self.seen["map"]
        one_pair = copy.deepcopy(self.net)
        one_pair.outside_scorer, one_pair.outside_value = one_pair.scorer, one_pair.value
        with torch.no_grad():
            for a, b in zip(loaded(obs), one_pair(obs)):
                self.assertTrue(torch.equal(a, b))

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
                ("event", "option_keys", (0,), 5), ("event", "event", (), 5),
                ("event", "option_gold", (0,), -50), ("event", "option_hp", (0,), 10),
                ("event", "option_max_hp", (0,), -3), ("fight", "card_enchants", (0,), 2),
                ("card_pick", "asked_key", (), 541), ("card_pick", "asked_relic", (), 12)]:
            with self.subTest(field):
                self.assertGreater(self.changed(kind, field, col, value), 1e-6)

    @torch.no_grad()
    def test_same_cards_different_questions(self):
        # One digit per move from the audit, up to decisions 35 and 54.
        for seed, history, event, branches in [
                (535, "3211102420431024303310312014101130", "AROMA_OF_CHAOS", [1, 2]),
                (83, "32223104220131032012205107052110231076201320212302421", "WOOD_CARVINGS", [1, 3])]:
            with self.subTest(event), RunSim([f"zone-audit-{seed}"] * 2, slots=2) as sim:
                obs = sim.reset()
                for move in map(int, history):
                    obs, _ = sim.step([move, move])
                self.assertEqual(obs.run["event"][0], sim.run_vocab["event"]["EVENT." + event])
                pick, _ = sim.step(branches)
                self.assertTrue(pick.choosing.all())
                self.assertTrue(torch.equal(*pick.moves[2]))
                scores, _ = self.net(pick)
                self.assertFalse(torch.allclose(*scores))
                self.assertFalse(torch.allclose(*scores.softmax(dim=1)))

                # The previous option is the only difference between these two prompts.
                cleared = pick.run | {"asked_key": torch.zeros_like(pick.run["asked_key"])}
                same, _ = self.net(replace(pick, run=cleared))
                torch.testing.assert_close(*same)

    def test_every_new_part_can_learn(self):
        self.net.zero_grad()
        for obs, _ in self.seen.values():
            scores, guesses = self.net(obs)
            (scores[obs.moves[2]].square().sum() + guesses.square().sum()).backward()
        for name in ("relics", "potions", "rooms", "options", "situation", "offers"):
            for part, weight in getattr(self.net, name).named_parameters():
                with self.subTest(f"{name}.{part}"):
                    self.assertTrue(weight.grad.isfinite().all())
                    self.assertGreater(weight.grad.abs().sum().item(), 0)
        for grad in (self.net.options.project.weight.grad[:, -3:], self.net.situation.project.weight.grad):
            self.assertTrue((grad.abs().sum(dim=0) > 0).all())
        self.assertGreater(self.net.zone.weight.grad[3].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
