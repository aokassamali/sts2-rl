"""Padded and compact RunNet observations."""
import unittest

import torch

from sts2rl.agents.baseline import menu_offsets
from sts2rl.model import RunNet
from sts2rl.run_training import crop, forward, in_fight
from sts2rl.sim import BENCH, RunSim
from train_combat import tree


@unittest.skipUnless(BENCH.is_file(), "Requires Sts2Bench")
class ForwardTests(unittest.TestCase):
    def test_positions_and_empty_slots(self):
        with RunSim(["tune-0"], slots=1, acts=3) as sim:
            obs = sim.reset()
        obs.run["potion_ids"][0, 2] = 2
        obs.run["room_types"][0, 4] = 1
        obs.enemies["enemy_ids"][0, 1] = 2
        room, option = menu_offsets(obs)
        pos, target, legal = obs.moves
        pos[0, :3] = torch.tensor([room - obs.run["potion_ids"].shape[1] + 2, room + 4, option])
        target[0, 0] = obs.cards[0].shape[1] + 2
        legal[0, :3] = True
        small = crop(obs)
        room, option = menu_offsets(small)
        self.assertEqual(small.run["potion_ids"].tolist(), [[0, 0, 2]])
        self.assertEqual(small.moves[0][0, :3].tolist(), [room - 1, room + 4, option])
        self.assertEqual(small.moves[1][0, 0], small.cards[0].shape[1] + 2)
        self.assertEqual(small.enemies["power_ids"].shape, (1, 2, 1))
        self.assertGreaterEqual(small.piles[0].shape[1], 1)

    def test_mixed_scores_guesses_and_gradients(self):
        for acts in (1, 3):
            torch.manual_seed(3)
            with self.subTest(acts=acts), RunSim([f"tune-{i}" for i in range(8)], slots=8, acts=acts) as sim:
                net = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters))
                obs = sim.reset()
                frames = []
                for _ in range(33):
                    frames.append(obs)
                    obs, _ = sim.step(torch.multinomial(obs.moves[2].float(), 1).flatten())
                batch = tree(lambda *ts: torch.cat(ts), *frames)
                fighting = in_fight(batch, sim.run_vocab["choice"])
                self.assertTrue(fighting.any() and not fighting.all())

                def gradients(scores, guesses):
                    net.zero_grad()
                    (scores.softmax(1).square().sum(1) + guesses.square()).mean().backward()
                    return {k: p.grad for k, p in net.named_parameters()}

                scores, guesses = net(batch)
                expected = gradients(scores, guesses)
                s, g = forward(net, batch, "cpu")
                torch.testing.assert_close(s, scores[:, :s.shape[1]])
                torch.testing.assert_close(g, guesses)
                torch.testing.assert_close(gradients(s, g), expected)
