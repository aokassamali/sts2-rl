"""Integration tests for the locally built server."""
import os
import unittest

import numpy as np
import torch

from sts2rl.encoding.cards import CardEncoder, encode_hands
from sts2rl.encoding.enemies import EnemyEncoder, encode_enemies
from sts2rl.encoding.piles import PileEncoder
from sts2rl.encoding.player import PlayerEncoder, calculate_incoming_damage, player_features
from sts2rl.model import CombatTransformer, MoveScorer
from sts2rl.sim import BENCH, FightSim


SLIMES = "SLIMES_NORMAL"
BOSS = "LAGAVULIN_MATRIARCH_BOSS"


@unittest.skipUnless(BENCH.is_file(), "Build Sts2Bench with bash scripts/setup_sim.sh")
class FightSimTests(unittest.TestCase):
    def assert_padded(self, actual, expected):
        padded = torch.zeros(actual.shape, dtype=expected.dtype)
        padded[tuple(slice(n) for n in expected.shape)] = expected
        torch.testing.assert_close(actual, padded, rtol=0, atol=0)

    def test_encoders_and_moves(self):
        strike = dict(id="CARD.STRIKE_IRONCLAD", type="Attack", target_type="AnyEnemy",
                      cost=1, upgraded=False, can_play=True, stats={"damage": 6})
        defend = dict(strike, id="CARD.DEFEND_IRONCLAD", type="Skill", target_type="Self",
                      stats={"block": 5})
        bash = dict(strike, id="CARD.BASH", cost=2, stats={"damage": 8})
        hand = [strike, defend, defend, bash, defend]
        slimes = [dict(id="MONSTER." + name, hp=hp, max_hp=hp, block=0,
                       intents=[dict(type="Attack", damage=dmg, hits=1) if dmg else dict(type="StatusCard")])
                  for name, hp, dmg in [("TWIG_SLIME_M", 26, 0), ("LEAF_SLIME_M", 35, 0),
                                        ("TWIG_SLIME_S", 7, 4), ("LEAF_SLIME_S", 11, 3)]]
        boss = dict(id="MONSTER.LAGAVULIN_MATRIARCH", hp=222, max_hp=222, block=12,
                    intents=[dict(type="Sleep")], powers=[dict(id="POWER.PLATING_POWER", amount=12),
                                                         dict(id="POWER.ASLEEP_POWER", amount=3)])
        fights = iter([(SLIMES, "0", 80), (BOSS, "0", 80)])
        with FightSim([], slots=2, fights=fights) as sim:
            obs = sim.reset().to("cpu")
            for actual, expected in zip(obs.cards, encode_hands([hand, hand], sim.card_vocab)):
                self.assert_padded(actual, expected)
            draw = [dict(c, can_play=False) for c in (defend, strike)]
            for actual, expected in zip(obs.piles, encode_hands([draw, draw], sim.card_vocab), strict=True):
                self.assertEqual(actual.shape[:2], (2, 40))
                self.assert_padded(actual, expected)
            self.assertEqual(obs.copies.shape, (2, 3, 40))
            self.assert_padded(obs.copies, torch.tensor([[[1., 4.]]] * 2))
            for k, expected in encode_enemies([slimes, [boss]], sim.enemy_vocab).items():
                self.assert_padded(obs.enemies[k], expected)
            stats = [player_features(80, 80, 0, 3, 3, 99, 1, 0, 1, 1, calculate_incoming_damage(es))
                     for es in (slimes, [boss])]
            torch.testing.assert_close(obs.player[0], torch.tensor(stats), rtol=0, atol=0)
            self.assertEqual(obs.player[1].shape[:2], (2, 1))

            enemy_encoder = EnemyEncoder(sim.enemy_vocab)
            card_encoder = CardEncoder(sim.card_vocab)
            cards, cm = card_encoder(*obs.cards)
            enemies, em = enemy_encoder(**obs.enemies)
            player = PlayerEncoder(enemy_encoder.power_encoder)(*obs.player)
            piles = PileEncoder()(card_encoder(*obs.piles)[0], obs.copies)
            out, _ = CombatTransformer()(player, cards, cm, enemies, em, piles,
                                         *(cards[:, :0], cm[:, :0]) * 4)
            scores = MoveScorer()(out, *obs.moves)
            card, target, mask = obs.moves
            self.assertTrue(torch.equal(scores.isfinite(), mask))
            self.assertEqual(card[0, mask[0]].tolist(), [0, 1, 1, 1, 1, 2, 3, 4, 4, 4, 4, 5])
            self.assertEqual(target[0, mask[0]].tolist(), [0, 11, 12, 13, 14, 0, 0, 11, 12, 13, 14, 0])
            for invalid in ([-1, 0], [12, 0], [0, 100], [0], [1.5, 0]):
                with self.assertRaises(ValueError):
                    sim.step(invalid)
            new, results = sim.step(torch.tensor([9, 0]))
            self.assertFalse(results[0].ended)
            self.assertEqual(obs.enemies["enemy_ids"][0].count_nonzero(), 4)
            self.assertEqual(new.enemies["enemy_ids"][0].count_nonzero(), 3)
            self.assertEqual(new.enemies["enemy_ids"][0, 2], obs.enemies["enemy_ids"][0, 3])

    def test_piles_ignore_draw_order(self):
        fights = [(BOSS, seed, 80) for seed in ("4", "87")]
        with FightSim([], slots=2, fights=fights) as sim:
            obs = sim.reset()
            for array in (*obs.cards, *obs.piles, obs.copies):
                self.assertTrue(torch.equal(array[0], array[1]))
            ids = sim.card_vocab["card"]
            deck = [ids["CARD.STRIKE_IRONCLAD"]] * 5 + [ids["CARD.DEFEND_IRONCLAD"]] * 4 + [ids["CARD.BASH"]]
            hand = obs.cards[0][0, :5].tolist()
            draw = obs.piles[0][0].repeat_interleave(obs.copies[0, 0].long()).tolist()
            self.assertCountEqual(hand + draw, deck)

            # Drawing the rest of the deck reveals two different orders.
            obs, _ = sim.step([0, 0])
            self.assertFalse(torch.equal(*obs.cards[0]))
            discard = obs.piles[0][0].repeat_interleave(obs.copies[0, 1].long()).tolist()
            self.assertCountEqual(discard, hand)
            self.assertEqual(obs.copies.sum(dim=2).tolist(), [[0, 5, 0]] * 2)

    def test_exhaust_and_changed_damage(self):
        fights = [(BOSS, "0", 80, [card] * 10) for card in ("CARD.OFFERING", "CARD.RAMPAGE")]
        with FightSim([], slots=2, fights=fights) as sim:
            sim.reset()
            obs, _ = sim.step([1, 1])
            ids = sim.card_vocab["card"]
            self.assert_padded(obs.piles[0], torch.tensor([[ids["CARD.OFFERING"], 0],
                                                           [ids["CARD.RAMPAGE"]] * 2]))
            self.assert_padded(obs.copies, torch.tensor([[[2., 0.], [0., 0.], [1., 0.]],
                                                         [[5., 0.], [0., 1.], [0., 0.]]]))
            self.assertEqual(obs.piles[5][1, :2, 0].tolist(), [10, 15])

    def test_discard_choice(self):
        with FightSim([], slots=1, fights=[(BOSS, "0", 80, ["CARD.HEADBUTT"] * 10)]) as sim:
            sim.reset()
            sim.step([0])
            obs, _ = sim.step([1])
            self.assertTrue(obs.choosing[0])
            # Five offered discards still count. The Headbutt in play doesn't.
            self.assertEqual(obs.zone[0, :9].tolist(), [1] * 4 + [2] * 5)
            self.assertEqual(obs.copies[0].sum(dim=1).tolist(), [0, 5, 0])

    def test_pile_overflow(self):
        def fights():
            yield BOSS, "0", 80, [card for card, _ in sim.ironclad[:46]]

        with FightSim([], slots=1, fights=fights()) as sim:
            obs = sim.reset()
            self.assertFalse(obs.copies.any())
            _, (r,) = sim.step([0])
            self.assertEqual((r.outcome, r.decisions), (4, 0))
            self.assertIn("InvalidOperationException: More than 40 different pile cards", r.error)

    def test_default_sequence_and_shrink(self):
        groups = ["SHRINKER_BEETLE_WEAK", SLIMES]
        with FightSim(groups, slots=2) as sim:
            sim.reset()
            obs, results = sim.step([0, 0])
            self.assertEqual([(r.number, r.encounter, r.seed) for r in results],
                             [(0, groups[0], "0"), (1, groups[1], "1")])
            self.assertEqual(obs.player[1][0, 0, 0], sim.enemy_vocab["power"]["POWER.SHRINK_POWER"])
            self.assertEqual(obs.cards[5][0, :5, 0].tolist(), [4, 4, 4, 4, 5])

    def test_unmovable_only_doubles_move_block(self):
        deck = ["CARD.UNMOVABLE", "CARD.PILLAR_OF_CREATION", "CARD.SHROUD", "CARD.DEFEND_IRONCLAD"]
        with FightSim([], slots=1, fights=[(BOSS, "0", 80, deck)]) as sim:
            obs = sim.reset()
            ids = sim.card_vocab["card"]
            pos = obs.cards[0][0].tolist().index(ids[deck[0]]) + 1
            move = (obs.moves[0][0] == pos).nonzero().item()
            obs, _ = sim.step([move])
            cards, _, _, _, keys, amounts = obs.cards
            for name, block in zip(deck[1:], (2, 3, 10)):
                with self.subTest(card=name):
                    i = cards[0].tolist().index(ids[name])
                    mask = keys[0, i] == sim.card_vocab["effect"]["block"]
                    self.assertEqual(amounts[0, i, mask].item(), block)

    def test_custom_deck(self):
        deck = ["CARD.ANGER", "CARD.ARMAMENTS", "CARD.HEADBUTT"] * 5
        starter = ["CARD.STRIKE_IRONCLAD"] * 5 + ["CARD.DEFEND_IRONCLAD"] * 4 + ["CARD.BASH"]
        fight = (BOSS, "0", 80)
        fights = [(*fight, deck), fight, (*fight, deck), (*fight, starter)]
        with FightSim([], slots=1, fights=fights) as sim:
            self.assertIn(("CARD.BASH", "Basic"), sim.ironclad)
            self.assertIn(("CARD.ANGER", "Common"), sim.ironclad)
            self.assertNotIn("CARD.TANK", dict(sim.ironclad))
            obs = sim.reset()
            traces = []
            # This boss adds no cards. End every turn to draw through reshuffles.
            for expected in (deck, starter, deck, starter):
                draws, trace = [], []
                while True:
                    self.assertFalse(obs.cards[3][0, :, 1].any())
                    draws.extend(i for i in obs.cards[0][0].tolist() if i)
                    trace.append(vars(obs))
                    obs, (r,) = sim.step([0])
                    if r.ended:
                        break
                self.assertEqual(r.outcome, 2)
                ids = [sim.card_vocab["card"][c] for c in expected]
                self.assertCountEqual(draws[:len(ids)], ids)
                self.assertEqual(set(draws), set(ids))
                traces.append((trace, r[3:]))
            torch.testing.assert_close(traces[:2], traces[2:], rtol=0, atol=0)

    def test_invalid_deck(self):
        for deck in (["CARD.BASH"] * 65, ["CARD.UNKNOWN"]):
            with FightSim([], slots=1, fights=[(BOSS, "0", 80, deck)]) as sim:
                with self.assertRaises(ValueError):
                    sim.reset()

    def test_restart_and_cleanup(self):
        fights = iter([(SLIMES, "0", 1), (BOSS, "seed-é", 100)])
        with self.assertRaisesRegex(ValueError, "forbidden"):
            with FightSim([], slots=1, fights=fights) as sim:
                self.assertEqual(os.sched_getaffinity(sim.process.pid), {min(os.sched_getaffinity(0))})
                sim.reset()
                obs, (r,) = sim.step(np.array([0], dtype=np.int32))
                self.assertTrue(r.ended)
                self.assertEqual(tuple(r), (0, SLIMES, "0", 2, 0, 1, 1, 1, None))
                self.assertEqual(obs.player[0][0, 0], 1)
                _, (r,) = sim.step([0])
                self.assertEqual((r.number, r.encounter, r.seed), (1, BOSS, "seed-é"))
                sim.step([-1])
        self.assertEqual(sim.process.returncode, 0)
        sim.close()

    def test_opening_and_mid_fight_choices(self):
        fights = [("FOSSIL_STALKER_NORMAL", "9", 80), ("CORPSE_SLUGS_WEAK", "4", 80),
                  (BOSS, "14", 80), ("SLIMES_WEAK", "618", 80)]
        with FightSim([], slots=4, fights=fights, random_loadout=True, max_cards=32) as sim:
            obs = sim.reset().to("cpu")
            self.assertEqual(obs.choosing.tolist(), [True, True, False, False])
            self.assertEqual(obs.picks.tolist(), [[1, 1], [0, 5], [0, 0], [0, 0]])
            self.assertEqual(obs.zone[0, :10].tolist(), [1] * 5 + [2] * 5)
            offered = obs.cards[0][0, 5:10].tolist()
            self.assertEqual(offered, sorted(offered))
            self.assertFalse(obs.source.any())
            with self.assertRaises(ValueError):
                sim.step([0, 1, 5, 0])
            obs, results = sim.step([5, 1, 5, 0])
            self.assertEqual((results[3].outcome, results[3].decisions), (1, 0))
            self.assertEqual(obs.choosing.tolist(), [True, True, True, False])
            self.assertEqual(obs.picks.tolist(), [[1, 1], [0, 5], [1, 1], [0, 0]])
            self.assertTrue(obs.picked[1, 0])
            self.assertNotIn(1, obs.moves[0][1].tolist())
            self.assertEqual(obs.source[2], sim.card_vocab["card"]["CARD.THINKING_AHEAD"])
            self.assertFalse(obs.moves[1].any())
            obs, results = sim.step([1, 0, 1, 0])
            self.assertFalse(obs.choosing.any())
            self.assertFalse(obs.picks.any())
            self.assertFalse(obs.picked.any())
            self.assertTrue(all(r.outcome == 0 for r in results[:3]))

    def test_effect_amounts_and_upgrade(self):
        fights = [(SLIMES, "31", 80), (SLIMES, "49", 80)]
        with FightSim([], slots=2, fights=fights, random_loadout=True) as sim:
            obs = sim.reset()
            effects = {i: key for key, i in sim.card_vocab["effect"].items()}
            for row, col, name, stats in [(0, 1, "OFFERING", dict(energy=2, cards=3)),
                                          (1, 4, "POMMEL_STRIKE", dict(damage=10, cards=2))]:
                self.assertEqual(obs.cards[0][row, col], sim.card_vocab["card"]["CARD." + name])
                ids = obs.cards[4][row, col].tolist()
                amounts = obs.cards[5][row, col].tolist()
                self.assertEqual({effects[i]: amount for i, amount in zip(ids, amounts) if i}, stats)

    def test_overflow_is_a_fight_error(self):
        fights = [(BOSS, "14", 80), ("FOSSIL_STALKER_NORMAL", "9", 80), (BOSS, "14", 80)]
        with FightSim([], slots=1, fights=fights, random_loadout=True, max_cards=5) as sim:
            sim.reset()
            obs, (r,) = sim.step([5])
            self.assertEqual((r.outcome, r.decisions), (4, 1))
            self.assertIn(f"slot=0 encounter={BOSS} seed=14", r.error)
            self.assertIn("More than 5 cards", r.error)
            self.assertEqual(obs.moves[2].sum(), 1)
            obs, (r,) = sim.step([0])
            self.assertEqual((r.outcome, r.decisions), (4, 0))
            self.assertIn("slot=0 encounter=FOSSIL_STALKER_NORMAL seed=9", r.error)
            self.assertEqual(obs.cards[0].count_nonzero(), 5)

    def test_server_death(self):
        with FightSim([SLIMES], slots=1) as sim:
            sim.reset()
            sim._stderr.write(b"diagnostic from stderr")
            sim._stderr.flush()
            sim.process.kill()
            sim.process.wait()
            with self.assertRaisesRegex(RuntimeError, "diagnostic from stderr"):
                sim.step([0])
