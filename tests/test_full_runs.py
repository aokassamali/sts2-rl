"""Act boundaries and compatibility of the one- and multi-act protocols."""
import hashlib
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
    def test_ascension_zero_frames(self):
        # Raw frames from reset through the winning move of each run, before Ascension support.
        expected = {
            1: "3f9229d0335af3fc667c11ddd4359c3e70b78f81fd980b9e743d26bd6e23efe4",
            2: "db5ebba3e338af7a95872b5d1531112adb325f80af285e49aafd9dc511754c36",
            3: "635b144db2abd1f3fcde3b321411a481d795a15dd49164db7917fb1121128683",
        }
        for acts, digest in expected.items():
            with self.subTest(acts=acts), RunSim([(0, 99999)], slots=1, acts=acts, ascension=0) as sim:
                rng = random.Random(0)
                frame = sim._exchange()
                old_size = frame.dtype.fields["boss2"][1]
                trace = hashlib.sha256(frame.tobytes()[:old_size])
                while not frame["result"][0, 0]:
                    frame = sim._exchange([rng.choice(np.flatnonzero(frame["move_mask"][0]))])
                    trace.update(frame.tobytes()[:old_size])
                self.assertEqual(trace.hexdigest(), digest)

    def test_ascension_ten_start(self):
        for level in (-1, 11):
            with self.assertRaises(ValueError):
                RunSim([0], ascension=level)
        with RunSim([0], slots=1, ascension=10) as sim:
            obs = sim.reset()
            bane = sim.card_vocab["card"]["CARD.ASCENDERS_BANE"]
            self.assertEqual(obs.copies[0, 0, obs.piles[0][0] == bane].item(), 1)
            self.assertEqual(obs.run["potion_slots"].item(), 2)  # Three at A0.
            self.assertEqual(obs.player[0][0, 9].item(), 1.)

    def test_double_boss(self):
        rng = random.Random(0)
        with RunSim([(0, 99999)], slots=1, acts=3, ascension=10) as sim:
            obs = sim.reset()
            boss = sim.run_vocab["room_type"]["boss"]
            seen = set()
            while True:
                obs, (r,) = sim.step([random_move(obs, rng)])
                self.assertEqual((r.boss_lost, r.boss_share), (0, 0))
                if r.ended:
                    break
                if r.act != 3:
                    self.assertEqual(obs.run["boss2"].item(), 0)
                    continue
                self.assertEqual(r.bosses_beaten, 2)
                self.assertEqual(r.boss_step, 2 if r.floor <= 48 else 3)
                self.assertEqual(obs.run["boss2"].item(), sim.encounters.index("QUEEN_BOSS") + 1)
                # Check every choice, including the card pick that opens the second fight.
                expected = "AEONGLASS_BOSS" if r.floor <= 48 else "QUEEN_BOSS"
                self.assertEqual(sim.encounters[obs.run["boss"].item() - 1], expected)
                if r.floor in (34, 47, 48, 49):
                    seen.add(r.floor)
                    rooms = obs.run["room_types"][0]
                    ahead = obs.run["room_ahead"][0, :, boss - 1]
                    if r.floor < 49:
                        self.assertEqual(rooms[0] == boss, r.floor >= 47)
                        self.assertTrue((ahead[rooms != 0] == {34: 2, 47: 1, 48: 0}[r.floor]).all())
                    else:
                        self.assertFalse(rooms.any())
            self.assertEqual((r.outcome, r.floor, r.bosses_beaten), (1, 48 + 1, 3), r)
            self.assertEqual(r.boss_step, 4)
            self.assertEqual(seen, {34, 47, 48, 49})

    def test_kin_loss_counts_the_removed_follower_and_resets_between_games(self):
        # Seed 2 reaches the Kin with all three enemies at full health.
        with RunSim([(2, 600), (2, 600), (1, 600)], slots=1) as sim:
            obs = sim.reset()
            for seed, stop_at, expected in [(2, 2, 104 / 307), (2, 3, 0.), (1, 0, 0.)]:
                rng = random.Random(seed)
                while True:
                    living = int(obs.enemies["enemy_ids"].count_nonzero())
                    at_boss = living and not obs.run["room_types"].any()
                    if at_boss and living <= stop_at and obs.moves[2][0, 0]:
                        move = 0  # Pass until death. One follower died, or we never attacked.
                    else:
                        move = random_move(obs, rng)
                    obs, (r,) = sim.step([move])
                    if r.ended:
                        break
                    self.assertEqual((r.boss_step, r.boss_lost, r.boss_share), (0, 0, 0))
                self.assertEqual((r.outcome, r.boss_step, r.boss_lost), (2, 0, int(seed == 2)))
                # 59 + 58 + 190 at entry. In the first game 47 + 156 remain.
                self.assertAlmostEqual(r.boss_share, expected)

    def test_boss_health_across_form_changes(self):
        with RunSim([(0, 980), (4, 2400)], slots=1, acts=3) as sim:
            # The Giant's real bar is empty. Its explosion kills the player.
            rng = random.Random(0)
            obs = sim.reset()
            while True:
                before = obs
                obs, (r,) = sim.step([random_move(obs, rng)])
                if r.ended:
                    break
            self.assertGreater(before.enemies["enemy_stats"][0, 0, 1], 999000000)
            self.assertEqual((r.outcome, r.boss_lost, r.boss_share), (2, 1, 1.))

            # Stop attacking Test Subject as soon as the second bar appears.
            rng = random.Random(4)
            subject = sim.enemy_vocab["enemy"]["MONSTER.TEST_SUBJECT"]
            while True:
                before = obs
                second = obs.enemies["enemy_ids"][0, 0] == subject and obs.enemies["enemy_stats"][0, 0, 1] == 200
                move = 0 if second and obs.moves[2][0, 0] else random_move(obs, rng)
                obs, (r,) = sim.step([move])
                if r.ended:
                    break
            self.assertEqual(before.enemies["enemy_stats"][0, 0, :2].tolist(), [200, 200])
            self.assertEqual((r.outcome, r.boss_step, r.boss_lost), (2, 2, 4))
            self.assertAlmostEqual(r.boss_share, 100 / (100 + 200 + 300))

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
            self.assertEqual(frame["boss_result"].tolist(), [[1, 0, 0, 0]])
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
                    self.assertEqual(r.boss_step, 4 if r.bosses_beaten == 3 else r.bosses_beaten)
                    self.assertEqual((r.boss_lost, r.boss_share), (0, 0))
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

    def test_later_event_buttons(self):
        # (seed, decision, cards bundled with their option, amounts on the buttons)
        screens = [
            (2, 433, [], dict(gold=[35, 0], hp=[0, -5])),
            (3, 393, [], dict(hp=[0, -5, -15])),
            (5, 783, [("DEBT", 2)], {}),
            (6, 290, [("ULTIMATE_STRIKE", 1), ("ULTIMATE_DEFEND", 2)], {}),
            (9, 763, [("EXTERMINATE", 1), ("SQUASH", 2)], {}),
            (9, 764, [("NORMALITY", 1)], {}),
            (12, 995, [], dict(max_hp=[0, 31, 0])),
            (37, 460, [], dict(max_hp=[0, -9, 0])),
            (43, 560, [], dict(gold=[888, 0, 0])),
            (66, 531, [], dict(hp=[0, -6], max_hp=[10, 0])),
        ]
        seeds = [(seed, 99999) for seed, *_ in screens]
        with RunSim(seeds, slots=1, acts=3) as sim:
            for seed, step, cards, amounts in screens:
                with self.subTest(seed=seed, step=step):
                    rng = random.Random(seed)
                    obs = sim.reset()
                    for _ in range(step):
                        obs, _ = sim.step([random_move(obs, rng)])
                    self.assertEqual(obs.run["choice"].item(), sim.run_vocab["choice"]["event"])
                    self.assertEqual([(card, bundle) for card, bundle in
                                      zip(obs.cards[0][0].tolist(), obs.run["bundle"][0].tolist()) if bundle],
                                     [(sim.card_vocab["card"]["CARD." + name], n) for name, n in cards])
                    for field, values in amounts.items():
                        self.assertEqual(obs.run["option_" + field][0, :len(values)].tolist(), values)

    def test_weak_modifies_mad_science_damage_even_on_a_skill(self):
        with RunSim([(122, 99999)], slots=1, acts=3) as sim:
            rng = random.Random(122)
            obs = sim.reset()
            for _ in range(1358):
                obs, _ = sim.step([random_move(obs, rng)])
            cards, types, _, _, effects, amounts = obs.cards
            self.assertEqual(cards[0, 2], sim.card_vocab["card"]["CARD.MAD_SCIENCE"])
            self.assertEqual(types[0, 2], sim.card_vocab["type"]["Skill"])
            damage = effects[0, 2] == sim.card_vocab["effect"]["damage"]
            self.assertEqual(amounts[0, 2, damage].item(), 9)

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
                        if r.seed == "2":
                            self.assertEqual((r.boss_step, r.boss_lost), (1, 2))
                            self.assertAlmostEqual(r.boss_share, (321 - 135) / 321)
                        else:
                            self.assertEqual((r.boss_lost, r.boss_share), (0, 0))
            self.assertEqual(slots, 9)
            self.assertEqual(faces, 134)  # Calamity and Snecko Eye
            self.assertEqual(cards, 117)  # Headbutt shows the discard pile beside the hand.
            self.assertEqual(ended, {"2": (2, 2, 1), "22": (2, 3, 2), "443": (3, 3, 2)})
        with self.assertRaises(ValueError):
            RunSim([0], acts=4)
