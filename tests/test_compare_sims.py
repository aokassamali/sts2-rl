"""Record and compare synthetic fights without starting either engine."""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from compare_sims import Mismatch, compare_fight, load_or_record, record, report


def state(hp):
    intent = dict(type="Attack", damage=4, hits=2)
    enemy = dict(id="MONSTER.SLIME", hp=hp, max_hp=12, block=0, intents=[intent], powers=[])
    player = dict(hp=80, max_hp=80, block=0, powers=[])
    strike = dict(id="CARD.STRIKE", upgraded=False, cost=1, can_play=True, target_type="AnyEnemy")
    return dict(round=1, energy=3, max_energy=3, hand=[strike], enemies=[enemy], player=player,
                draw_pile_count=5, discard_pile_count=0)


class RecordingTests(unittest.TestCase):
    def play(self, end):
        opening = state(12)
        opening.update(decision="combat_play", player_powers=None)
        opening["hand"][0]["index"] = opening["enemies"][0]["index"] = 0
        send = Mock(side_effect=[dict(decision="map_select"), dict(player=dict(hp=999, max_hp=999)),
                                 opening, end or opening])
        with patch("compare_sims.open_engine", return_value=nullcontext(send)):
            fight = record("SLIMES_NORMAL", 10, 999)
        self.assertEqual(send.call_args_list[0].args[0]["seed"], "10")
        self.assertEqual(send.call_args_list[1].args[0], dict(cmd="set_player", hp=999, max_hp=999))
        self.assertEqual(send.call_count, 4)
        return fight

    def test_final_hp_and_local_randomness(self):
        before = random.getstate()
        end = dict(decision="card_reward", player=dict(hp=97))
        fight = self.play(end)
        self.assertEqual(fight["result"], dict(won=True, hp=97, turns=1))
        self.assertEqual(fight["moves"], self.play(end)["moves"])
        self.assertEqual(random.getstate(), before)

    def test_retry_failed_recording_then_reuse_success(self):
        failed = self.play(TimeoutError("Engine timeout"))
        finished = self.play(dict(decision="card_reward", player=dict(hp=97)))
        with TemporaryDirectory() as directory:
            args = (Path(directory), "SLIMES_NORMAL", 10, {"version": 1}, False)
            with patch("compare_sims.record", side_effect=[failed, finished]) as recorder:
                self.assertEqual(load_or_record(*args), (failed, False))
                self.assertEqual(load_or_record(*args), (finished, False))
                self.assertEqual(load_or_record(*args), (finished, True))
                self.assertEqual(recorder.call_count, 2)

    def test_unexpected_decision(self):
        fight = self.play(dict(decision="card_select"))
        self.assertIn("card_select", fight["error"])
        self.assertEqual(fight["error_decision"], 2)
        self.assertIsNone(fight["result"])

    def test_cap_only_applies_if_still_in_combat(self):
        with patch("compare_sims.MAX_DECISIONS", 1):
            fight = self.play(None)
            finished = self.play(dict(decision="game_over", victory=False, player=dict(hp=0)))
        self.assertIn("decision cap", fight["error"])
        self.assertEqual(len(fight["states"]), 1)
        self.assertIsNone(fight["result"])
        self.assertEqual(finished["result"], dict(won=False, hp=0, turns=1))


class CompareTests(unittest.TestCase):
    def setUp(self):
        move = dict(cmd="action", action="play_card", args=dict(card_index=0, target_index=0))
        self.real = dict(encounter="SLIMES_NORMAL", seed="10", hp=80, moves=[move, move],
                         states=[state(12), state(6)], result=dict(won=True, hp=80, turns=1))
        self.sim = deepcopy(self.real)

    def test_equal_fights(self):
        self.assertEqual(compare_fight(self.real, self.sim, {}), (2, None))
        text, failed = report([self.real], [self.sim], {})
        self.assertFalse(failed)
        self.assertIn("1/1", text)

    def test_enemy_hp_and_last_move(self):
        self.sim["states"][1]["enemies"][0]["hp"] = 5
        self.sim["result"]["won"] = False
        self.assertEqual(compare_fight(self.real, self.sim, {}),
                         (2, Mismatch(2, "enemies[0].hp", 6, 5)))
        text, failed = report([self.real], [self.sim], {})
        self.assertTrue(failed)
        self.assertIn("SLIMES_NORMAL seed=10 decision=2", text)
        self.assertIn('"target_index": 0', text)
        self.assertIn("field=enemies[0].hp real=6 sim=5", text)
        self.assertIn("enemies[].hp 1", text)
        self.assertIn("MONSTER.SLIME 1", text)
        self.assertNotIn("result.won", text)

    def test_intent_damage(self):
        self.sim["states"][0]["enemies"][0]["intents"][0]["damage"] = 8
        self.assertEqual(compare_fight(self.real, self.sim, {}),
                         (1, Mismatch(1, "enemies[0].intents[0].damage", 4, 8)))

    def test_missing_field(self):
        del self.sim["states"][0]["enemies"][0]["intents"][0]["hits"]
        self.assertEqual(compare_fight(self.real, self.sim, {}),
                         (1, Mismatch(1, "enemies[0].intents[0].hits", 2, "<missing>")))

    def test_missing_decision(self):
        self.sim["states"].pop()
        self.assertEqual(compare_fight(self.real, self.sim, {}),
                         (1, Mismatch(2, "decisions", 2, 1)))

    def test_extra_decision(self):
        self.sim["states"].append(state(1))
        self.sim["result"] = None
        self.assertEqual(compare_fight(self.real, self.sim, {}),
                         (2, Mismatch(3, "decisions", 2, 3)))

    def test_different_result(self):
        self.sim["result"]["hp"] = 74
        self.assertEqual(compare_fight(self.real, self.sim, {}),
                         (2, Mismatch(3, "result.hp", 80, 74)))

    def test_sim_error_after_first_state(self):
        self.sim["states"].pop()
        self.sim.update(error="Rejected card", error_decision=1, result=None)
        self.assertEqual(compare_fight(self.real, self.sim, {}),
                         (1, Mismatch(1, "error", None, "Rejected card")))
        text, failed = report([self.real], [self.sim], {})
        self.assertTrue(failed)
        self.assertIn("errors=1 unfinished=1", text)
        self.assertIn("decision=1 last_move={", text)

    def test_earlier_difference_does_not_hide_an_error(self):
        self.sim["states"][0]["round"] = 2
        self.sim.update(error="Unexpected card_select", error_decision=2, result=None)
        text, failed = report([self.real], [self.sim], {})
        self.assertTrue(failed)
        self.assertIn("decision=1 last_move=null field=round", text)
        self.assertIn('sim_error_at_2="Unexpected card_select"', text)

    def test_player_power_names_and_order(self):
        self.real["states"][0]["player"]["powers"] = [
            dict(name="Weak", amount=2), dict(name="Shrink", amount=-1)]
        self.sim["states"][0]["player"]["powers"] = [
            dict(id="SHRINK_POWER", amount=-1), dict(id="WEAK_POWER", amount=2)]
        names = {"WEAK_POWER": "Weak", "SHRINK_POWER": "Shrink"}
        self.assertEqual(compare_fight(self.real, self.sim, names), (2, None))
        del names["SHRINK_POWER"]
        _, mismatch = compare_fight(self.real, self.sim, names)
        self.assertEqual(mismatch, Mismatch(1, "player.powers[0].name", "Shrink",
                                            "<unmapped SHRINK_POWER.title>"))

    def test_hand_order_matters(self):
        for fight in (self.real, self.sim):
            hand = fight["states"][0]["hand"]
            hand.append(dict(hand[0], id="CARD.BASH"))
        self.sim["states"][0]["hand"].reverse()
        self.assertEqual(compare_fight(self.real, self.sim, {}),
                         (1, Mismatch(1, "hand[0].id", "CARD.STRIKE", "CARD.BASH")))
