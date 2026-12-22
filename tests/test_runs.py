"""Integration tests for Act 1 decisions from the local server."""
import math
import os
import random
import unittest

import torch

from sts2rl.sim import BENCH, FightSim, RunResult, RunSim


def legal(obs, row=0):
    pos, target, mask = (t[row] for t in obs.moves)
    return list(zip(pos[mask].tolist(), target[mask].tolist()))


def gold(obs):
    return round(math.expm1(float(obs.player[0][0, 7]) * math.log1p(100)))


def floor(obs):
    return round(float(obs.player[0][0, 11]) * 50)


@unittest.skipUnless(BENCH.is_file(), "Build Sts2Bench with bash scripts/setup_sim.sh")
class RunSimTests(unittest.TestCase):
    def test_neow_bundles_and_map(self):
        with RunSim(iter([0, ("0", 99999)]), slots=2) as sim:
            obs = sim.reset().to("cpu")
            v = sim.run_vocab
            ntypes = len(v["room_type"]) - 1
            shapes = dict(choice=(), boss=(), relic_ids=(24,), relic_counters=(24,),
                          potion_ids=(8,), potion_slots=(), room_types=(7,),
                          room_ahead=(7, ntypes, 2), event=(), option_kinds=(16,),
                          option_keys=(16,), option_relics=(16,), option_potions=(16,),
                          option_prices=(16,), card_prices=(32,), bundle=(32,))
            self.assertEqual({k: tuple(t.shape) for k, t in obs.run.items()},
                             {k: (2, *shape) for k, shape in shapes.items()})
            self.assertEqual(obs.cards[0].shape, (2, 32))
            self.assertEqual(obs.moves[2].shape, (2, 193))
            self.assertEqual(obs.copies.sum(dim=2).tolist(), [[10, 0, 0]] * 2)
            self.assertEqual(obs.run["choice"].tolist(), [v["choice"]["event"]] * 2)
            self.assertEqual(obs.run["event"].tolist(), [v["event"]["EVENT.NEOW"]] * 2)
            self.assertTrue(sim.encounters[obs.run["boss"][0] - 1].endswith("_BOSS"))
            self.assertEqual(obs.run["relic_ids"][0, 0], v["relic"]["RELIC.BURNING_BLOOD"])
            self.assertEqual(obs.run["option_relics"][0, 1], v["relic"]["RELIC.SCROLL_BOXES"])
            self.assertTrue(torch.equal(*obs.run["option_keys"]))
            self.assertTrue(all(1 <= k <= 1023 for k in obs.run["option_keys"][0, :3]))
            self.assertEqual(legal(obs), [(57, 0), (58, 0), (59, 0)])
            self.assertEqual(floor(obs), 1)
            with self.assertRaisesRegex(ValueError, "forbidden"):
                sim.step([0, 1])

            # Lost Coffer gives a potion and a skippable reward. Scroll Boxes offers two bundles.
            shown, results = sim.step([1, 2])
            self.assertEqual([(r.hp, r.max_hp, r.floor) for r in results],
                             [(80, 80, 1), (99999, 99999, 1)])
            self.assertEqual(shown.run["choice"].tolist(),
                             [v["choice"]["card_reward"], v["choice"]["card_pick"]])
            self.assertEqual(shown.run["potion_ids"][0].count_nonzero(), 1)
            self.assertEqual(legal(shown), [(0, 0), (1, 0), (2, 0), (3, 0)])
            self.assertEqual(legal(shown, 1), [(57, 0), (58, 0)])
            self.assertEqual(shown.run["bundle"][1, :6].tolist(), [1, 1, 1, 2, 2, 2])
            self.assertEqual(shown.run["option_kinds"][1, :2].tolist(),
                             [v["option_kind"]["card_bundle"]] * 2)
            self.assertFalse(shown.moves[2][1, 0])
            after, _ = sim.step([0, 2])
            self.assertEqual(after.copies.sum(dim=2).tolist(), [[10, 0, 0], [13, 0, 0]])
            self.assertTrue(torch.equal(obs.piles[0][0], after.piles[0][0]))
            for card in shown.cards[0][1, 3:6]:
                self.assertIn(card, after.piles[0][1])
            self.assertEqual(legal(after), [(50, 0), (51, 0), (52, 0)])
            for key in ("boss", "room_types", "room_ahead"):
                self.assertTrue(torch.equal(obs.run[key], after.run[key]))
            self.assertFalse(after.run["event"].any())
            self.assertFalse(after.run["option_keys"].any())

    def test_potion_positions_and_unknown_room(self):
        with RunSim([7], slots=1) as sim:
            sim.reset()
            path, _ = sim.step([2])
            self.assertEqual(path.run["potion_slots"][0], 4)
            self.assertEqual(path.run["potion_ids"][0].count_nonzero(), 2)
            self.assertEqual(legal(path), [(50, 0), (51, 0), (52, 0)])
            fight, _ = sim.step([2])
            self.assertEqual(fight.run["room_types"][0, 0], sim.run_vocab["room_type"]["?"])
            self.assertEqual(legal(fight)[0], (0, 0))
            self.assertIn((42, 0), legal(fight))
            self.assertIn((43, 33), legal(fight))
            self.assertNotIn((43, 0), legal(fight))
            after, _ = sim.step([legal(fight).index((43, 33))])
            self.assertEqual(after.run["potion_ids"][0, 1], 0)
            self.assertEqual(after.run["potion_ids"][0, 0], path.run["potion_ids"][0, 0])
            self.assertFalse((after.moves[0] == 43).any())

    def test_shop_price_and_removal(self):
        with RunSim([9], slots=1) as sim:
            sim.reset()
            sim.step([1])  # Golden Pearl
            obs, _ = sim.step([1])
            while obs.run["choice"][0] == sim.run_vocab["choice"]["fight"]:
                obs, _ = sim.step([int(obs.moves[2][0, 1])])
            self.assertEqual(obs.run["choice"][0], sim.run_vocab["choice"]["card_reward"])
            self.assertFalse(obs.run["option_prices"].any())
            shop, _ = sim.step([0])
            self.assertEqual(shop.run["choice"][0], sim.run_vocab["choice"]["shop"])
            self.assertEqual(legal(shop)[0], (0, 0))
            self.assertIn((57, 0), legal(shop))
            self.assertTrue(shop.run["option_prices"][0, 0] > 0)
            # Seven for sale and one removal slot per distinct starter card.
            self.assertEqual(shop.cards[0].count_nonzero(), 10)
            self.assertEqual(shop.zone[0].tolist(), [2] * 7 + [3] * 3 + [0] * 22)
            self.assertCountEqual(shop.cards[0][shop.zone == 3].tolist(),
                                  shop.piles[0][shop.piles[0] != 0].tolist())
            bought, _ = sim.step([1])
            self.assertEqual(gold(shop) - gold(bought), shop.run["card_prices"][0, 0])
            self.assertEqual(bought.copies.sum(), 11)
            self.assertIn(shop.cards[0][0, 0], bought.piles[0][0])
            self.assertEqual(bought.zone[0, :10].tolist(), [2] * 6 + [3] * 4)
            # The card we bought is now itself a removal candidate.
            card = shop.cards[0][0, 0]
            slot, = ((bought.cards[0][0] == card) & (bought.zone[0] == 3)).nonzero().flatten().tolist()
            removed, _ = sim.step([legal(bought).index((slot + 1, 0))])
            self.assertEqual(gold(bought) - gold(removed), bought.run["card_prices"][0, slot])
            self.assertEqual(removed.copies.sum(), 10)
            self.assertNotIn(card, removed.piles[0][0])
            self.assertFalse((removed.zone == 3).any())

    def test_hidden_draw_order_and_future_rewards(self):
        with RunSim([4, 27], slots=2) as sim:
            sim.reset()
            sim.step([2, 2])
            obs, _ = sim.step([1, 1])
            for tensor in (*obs.cards, *obs.piles, obs.copies):
                self.assertTrue(torch.equal(*tensor))
            for key, tensor in obs.run.items():
                if key.startswith("option_") or key in ("event", "bundle", "card_prices"):
                    self.assertFalse(tensor.any(), key)
            after, _ = sim.step([0, 0])
            self.assertFalse(torch.equal(*after.cards[0]))

    def test_spent_winged_boots(self):
        with RunSim([(5, 99999)], slots=1) as sim:
            sim.reset()
            obs, _ = sim.step([2])
            self.assertEqual(obs.run["relic_ids"][0, 1], sim.run_vocab["relic"]["RELIC.WINGED_BOOTS"])
            for move, counter in [(3, 3), (1, 2), (4, 1), (1, -1)]:
                obs, _ = sim.step([move])
                self.assertEqual(obs.run["relic_counters"][0, 1], counter)
                if counter == -1:
                    break
                while obs.run["choice"][0] == sim.run_vocab["choice"]["fight"]:
                    obs, _ = sim.step([int(obs.moves[2][0, 1])])
                obs, _ = sim.step([0])  # Skip the reward.

    def test_headbutt_and_room_ahead(self):
        with RunSim([(7, 99999)], slots=1) as sim:
            rng = random.Random(7)
            obs = sim.reset()
            v = sim.run_vocab
            ids = sim.card_vocab["card"]
            seen = set()
            for step in range(1, 1001):
                if obs.source[0] == ids["CARD.HEADBUTT"] and obs.copies[0, 1].max() > 32:
                    # Wriggler filled the discard pile. Hand cards retain individual positions.
                    infection = obs.cards[0] == ids["CARD.INFECTION"]
                    self.assertEqual((infection & (obs.zone == 2)).sum(), 1)
                    self.assertEqual((infection & (obs.zone == 1)).sum(), 3)
                    self.assertFalse(obs.moves[2][0, 0])
                    seen.add("headbutt")
                if obs.run["choice"][0] == v["choice"]["treasure"]:
                    self.assertEqual(legal(obs), [(0, 0), (57, 0)])
                    self.assertGreater(obs.run["option_relics"][0, 0], 1)
                    seen.add("treasure")
                if obs.run["choice"][0] == v["choice"]["rest"]:
                    self.assertFalse(obs.moves[2][0, 0])
                    self.assertIn((57, 0), legal(obs))
                    seen.add("rest")
                if floor(obs) == 13 and obs.run["choice"][0] == v["choice"]["map"]:
                    self.check_small_map(obs, v["room_type"])
                    seen.add("map")
                before = floor(obs)
                before_hp = round(100 * obs.player[0][0, 0].item())
                move = rng.choice(obs.moves[2][0].nonzero().flatten().tolist())
                obs, (r,) = sim.step([move])
                if r.ended:
                    self.assertIsInstance(r, RunResult)
                    self.assertEqual((r.outcome, r.floor, r.decisions), (1, before, step), r)
                    self.assertEqual(r.floor, 17)
                    # Burning Blood triggers on victory, before Act 2's full heal.
                    self.assertEqual(r.hp, before_hp + 6)
                    self.assertEqual(seen, {"headbutt", "map", "treasure", "rest"})
                    return
                self.assertEqual(r.floor, floor(obs))
            self.fail("Seed 7 did not finish")

    def check_small_map(self, obs, types):
        # Hand-drawn final fork of seed 7. Both routes rejoin at the boss.
        paths = {"shop": [("monster", "rest_site", "boss"), ("elite", "rest_site", "boss")],
                 "?": [("elite", "rest_site", "boss"), ("shop", "rest_site", "boss")]}
        self.assertEqual(obs.run["room_types"][0, :2].tolist(), [types[r] for r in paths])
        expected = torch.zeros_like(obs.run["room_ahead"][0])
        for col, routes in enumerate(paths.values()):
            for room, index in types.items():
                if index:
                    counts = [path.count(room) for path in routes]
                    expected[col, index - 1] = torch.tensor([min(counts), max(counts)])
        self.assertTrue(torch.equal(obs.run["room_ahead"][0], expected))

    def test_overflow_and_cpu_limit(self):
        with RunSim([0, 7], slots=1, max_cards=2) as sim:
            sim.reset()
            obs, (r,) = sim.step([2])
            self.assertEqual((r.outcome, r.decisions), (4, 1))
            self.assertIn("More than 2 cards", r.error)
            self.assertEqual(obs.run["choice"][0], sim.run_vocab["choice"]["event"])
        with self.assertRaises(ValueError):
            RunSim([0], threads=len(os.sched_getaffinity(0)) + 1)
        with FightSim(["SLIMES_NORMAL"], slots=1) as sim:
            self.assertEqual(sim.reset().run, {})
