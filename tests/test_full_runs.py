"""Act boundaries and compatibility of the one- and multi-act protocols."""
import random
import unittest

import numpy as np
import torch

from sts2rl.model import RunNet
from sts2rl.sim import BENCH, RunSim


def random_move(obs, rng, row=0):
    return rng.choice(obs.moves[2][row].nonzero().flatten().tolist())


@unittest.skipUnless(BENCH.is_file(), "Build Sts2Bench with bash scripts/setup_sim.sh")
class FullRunTests(unittest.TestCase):
    def test_first_act_frames(self):
        # Compare the original wire arrays, including raw player stats and padding.
        with RunSim([(7, 99999)], slots=1) as sim:
            old = (sim.encounters, sim.card_vocab, sim.enemy_vocab, sim.run_vocab)
            self.assertNotIn("act", sim._frame.names)
            frames, moves = [], []
            rng = random.Random(7)
            frame = sim._exchange()
            while not frame["result"][0, 0]:
                frames.append(frame)
                moves.append(rng.choice(np.flatnonzero(frame["move_mask"][0])))
                frame = sim._exchange([moves[-1]])
            self.assertEqual(frame["result"][0, 0], 1)
            win = frame["result"][0, 1:]

        with RunSim([(7, 99999)], slots=1, acts=3) as sim:
            self.assertEqual(len(sim.encounters), 80)
            self.assertEqual((sim.encounters[:42], sim.card_vocab, sim.enemy_vocab, sim.run_vocab), old)
            frame = sim._exchange()
            for step, (expected, move) in enumerate(zip(frames, moves)):
                self.assertEqual(frame["act"][0], 1)
                for name in expected.dtype.names:
                    a, b = expected[name], frame[name]
                    if name == "result":
                        if step:
                            self.assertEqual(b[0, 5:].tolist(), [1, 0])
                        b = b[:, :5]
                    if name == "card_pos":
                        # Potions start at 172, rooms and options at 184 and 191.
                        b = np.where(b >= 184, b - (184 - 50), np.where(b >= 172, b - (172 - 42), b))
                    if name == "target_pos":
                        b = np.where(b, b - (161 - 33), 0)
                    common = tuple(slice(min(x, y)) for x, y in zip(a.shape, b.shape))
                    self.assertEqual(np.count_nonzero(a), np.count_nonzero(b), (step, name))
                    self.assertEqual(a[common].tobytes(), b[common].tobytes(), (step, name))
                frame = sim._exchange([move])
            self.assertEqual(frame["result"].tolist(), [[0, *win, 1, 1]])
            self.assertEqual(frame["choice"][0], sim.run_vocab["choice"]["card_reward"])

    @torch.no_grad()
    def test_boss_rewards_heal_ancient_and_final_win(self):
        for acts in (2, 3):
            with self.subTest(acts=acts), RunSim([(0, 99999), "next"], slots=1, acts=acts) as sim:
                rng = random.Random(0)
                net = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters))
                obs = sim.reset()
                kinds = sim.run_vocab["choice"]
                act, beaten = 1, 0
                while True:
                    old_choice = obs.run["choice"].item()
                    obs, (r,) = sim.step([random_move(obs, rng)])
                    self.assertIsNone(r.error)
                    if r.bosses_beaten != beaten:
                        self.assertEqual(old_choice, kinds["fight"])
                        self.assertEqual(r.bosses_beaten, beaten + 1)
                        self.assertEqual(r.floor, [17, 33, 48][beaten])
                        beaten += 1
                        if beaten == acts:
                            self.assertEqual((r.outcome, r.act), (1, acts))
                            self.assertEqual(sim.current_seeds, ["next"])
                            self.assertEqual(obs.run["act"].item(), 1)
                            _, (next_run,) = sim.step([1])
                            self.assertEqual((next_run.act, next_run.bosses_beaten), (1, 0))
                            break
                        self.assertEqual(obs.run["choice"].item(), kinds["card_reward"])
                        self.assertLess(r.hp, r.max_hp)
                    self.assertFalse(r.ended, r)
                    self.assertEqual(obs.run["act"].item(), r.act)
                    if r.act != act:
                        act += 1
                        self.assertEqual((r.act, r.bosses_beaten, r.floor), (act, act - 1, {2: 18, 3: 34}[act]))
                        self.assertEqual(r.hp, r.max_hp)
                        self.assertEqual(obs.run["choice"].item(), kinds["event"])
                        self.assertEqual(obs.run["option_relics"].count_nonzero(), 3)
                        self.assertGreater(obs.run["room_types"].count_nonzero(), 0)
                        self.assertIn(obs.run["boss"].item(), range(43, 63) if act == 2 else range(63, 81))
                        scores, value = net(obs)
                        self.assertTrue(torch.equal(scores.isfinite(), obs.moves[2]))
                        self.assertTrue(value.isfinite().all())

    def test_large_piles_potion_belt_loss_and_cutoff(self):
        seeds = (2, 22, 443)
        with RunSim([(i, 99999) for i in seeds], slots=len(seeds), acts=3) as sim:
            obs = sim.reset()
            streams = [random.Random(i) for i in seeds]
            slots = faces = cards = 0
            ended = {}
            while len(ended) < len(seeds):
                slots = max(slots, obs.run["potion_slots"][1].item())
                faces = max(faces, obs.piles[0][2].count_nonzero().item())
                cards = max(cards, obs.cards[0][2].count_nonzero().item())
                obs, results = sim.step([random_move(obs, rng, i) for i, rng in enumerate(streams)])
                for r in results:
                    if r and r.ended:
                        ended[r.seed] = r.outcome, r.act, r.bosses_beaten
            self.assertEqual(slots, 9)
            self.assertEqual(faces, 134)  # Calamity and Snecko Eye
            self.assertEqual(cards, 117)  # Headbutt shows the discard pile beside the hand.
            self.assertEqual(ended, {"2": (2, 2, 1), "22": (2, 3, 2), "443": (3, 3, 2)})
        with self.assertRaises(ValueError):
            RunSim([0], acts=4)
