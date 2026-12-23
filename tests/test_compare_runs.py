"""Recorder and comparison checks that do not need either engine."""
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import compare_runs as runs
from sts2rl.client import open_engine


def card(name, hand_index=-1):
    return dict(id=name, hand_index=hand_index, upgraded=False, cost=1,
                type="Attack", target_type="AnyEnemy", stats=dict(damage=6))


class CompareRunsTests(unittest.TestCase):
    def test_parasol_asks_for_removal_after_buying_the_shop(self):
        before = [dict(id="LORDS_PARASOL")]
        after = before + [dict(id="PENDULUM"), dict(id="PETRIFIED_TOAD"), dict(id="BREAD")]
        steps = [
            dict(state=dict(decision="map_select", player=dict(relics=before))),
            dict(state=dict(decision="card_select", room="Shop", player=dict(relics=after))),
            dict(state=dict(decision="shop")),
        ]
        self.assertEqual(runs.asked(steps, 1), (0, "LORDS_PARASOL"))
        steps[0]["state"]["decision"] = "shop"
        after[-1]["id"] = "EMPTY_CAGE"
        self.assertEqual(runs.asked(steps, 1), (0, "EMPTY_CAGE"))

    def test_button_uses_its_own_visible_amounts(self):
        state = dict(player=dict(gold=81))
        item = dict(description="Gain {Gold} Gold. Lose {HpLoss} HP.",
                    vars=dict(Gold=60, HpLoss=8, Heal=14))
        self.assertEqual(runs.event_amounts(state, item, 0), (60, -8, 0))
        item["description"] = "Pay {Gold} Gold. Heal {Heal} HP."
        self.assertEqual(runs.event_amounts(state, item, 60), (0, 14, 0))
        item["description"] = "Heal to full HP. Receive Poor Sleep."
        self.assertEqual(runs.event_amounts(state, item, 0), (0, 0, 0))
        item["description"] = "Lose {HpLoss} Max HP."
        self.assertEqual(runs.event_amounts(state, item, 0), (0, 0, -8))

    def test_hand_and_deck_enchantment_names(self):
        hand = dict(card("strike"), enchantment="Royally Approved")
        deck = dict(card("strike"), enchantment_id="ROYALLY_APPROVED")
        self.assertEqual(runs.real_card(hand), runs.real_card(deck))
        self.assertNotEqual(runs.real_card(hand), runs.real_card(card("strike")))

    def test_room_counts_exclude_the_child_and_include_the_boss(self):
        boss = dict(row=3, col=2, type="Boss")
        left = dict(row=2, col=0, type="Unknown", children=[boss])
        right = dict(row=2, col=1, type="RestSite", children=[boss])
        start = dict(row=1, col=1, type="Monster", children=[left, right])
        graph = runs.Map(dict(rows=[[start], [left, right]], boss=boss),
                         ["monster", "?", "rest_site", "boss"])
        self.assertEqual(graph.rooms((0, 0), dict(relics=[])),
                         {(1, 1): ("monster", ((0, 0), (0, 1), (0, 1), (1, 1)))})
        self.assertEqual(graph.ahead[3, 2], ((0, 0),) * 4)

    def test_duplicate_cards_and_targets(self):
        enemies = [dict(id=name) for name in ("rat", "slime", "rat")]
        move = runs.action("play_card", card_index=2, target_index=2)
        self.assertEqual(runs.fight_action(dict(enemies=enemies), move, ["strike", "bash", "strike"]),
                         ("play", "strike", 1, ("rat", 1)))

    def test_multiselect_and_skip(self):
        cards = [card("strike"), card("strike"), card("bash")]
        state = dict(decision="card_select", cards=cards, min_select=1, max_select=3, hand=[])
        move = runs.action("select_cards", indices="0,1")
        first, second, third = runs.picks(state, move)
        self.assertEqual(len(first[1]), 2)
        self.assertIn(first[2], second[1])
        self.assertNotIn(first[2], third[1])
        self.assertEqual(third[2], runs.SKIP)
        for i in range(25):
            indices = runs.random_move(state, random.Random(i))["args"]["indices"].split(",")
            if "1" in indices:
                self.assertIn("0", indices[:indices.index("1")])

    def test_hand_copies_remain_separate(self):
        cards = [card("strike", 2), card("strike", 4)]
        state = dict(cards=cards, min_select=1, max_select=1, hand=cards)
        pick, = runs.picks(state, runs.action("select_cards", indices="1"))
        self.assertEqual(len(pick[1]), 2)
        self.assertEqual(pick[2][-1], 4)

    def test_set_player_rejects_side_effects(self):
        @contextmanager
        def engine(_):
            def send(cmd):
                if cmd["cmd"] == "start_run":
                    return dict(player=dict(hp=80, max_hp=80, gold=99))
                self.assertEqual(cmd, dict(cmd="set_player", hp=99999, max_hp=99999))
                return dict(player=dict(hp=99999, max_hp=99999, gold=0))
            yield send

        with patch.object(runs, "open_engine", engine):
            run = runs.record(2)
        self.assertIn("gold", run["error"])
        self.assertIsNone(run["result"])

    def test_resume_preserves_engine_errors(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(runs, "FOLDER", Path(folder)), \
                patch.object(runs, "build_observer"), patch.object(runs, "record") as record, \
                redirect_stdout(io.StringIO()):
            record.side_effect = [dict(result=None, steps=[], seed="a", error="timeout"),
                                  dict(result=dict(won=False), steps=[], seed="b")]
            runs.record_runs(1)
            runs.record_runs(1)
            self.assertEqual(record.call_count, 2)
            first, second = runs.recordings()
            self.assertEqual((first.stem, second.stem), ("1001", "1002"))
            self.assertEqual(json.loads(first.read_text())["error"], "timeout")
            self.assertFalse(json.loads(second.read_text())["result"]["won"])

    def test_custom_engine_path(self):
        with self.assertRaisesRegex(FileNotFoundError, "missing-observer"):
            with open_engine(Path("missing-observer.dll")):
                self.fail("started a missing engine")

    def test_engine_error_is_neither_a_loss_nor_a_mismatch(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as out:
            path = Path(folder) / "0001.json"
            runs.save(path, dict(result=None, error="timeout", seed="a", steps=[]))
            runs.compare([path], path.parent)
            self.assertIn("errors=1 finished=0 matched=0/0 choices=0", out.getvalue())

    def test_only_affordable_legal_purchases(self):
        player = dict(potions=[dict(id="ASHWATER")], potion_slots=1, relics=[], gold=100)
        state = dict(player=player, card_removal_cost=None, cards=[],
                     potions=[dict(is_stocked=True, index=0, cost=50)],
                     relics=[dict(is_stocked=True, index=0, cost=110)])
        self.assertEqual(runs.stock(state), [runs.action("leave_room")])

    def test_buy_and_remove_same_card_at_same_price(self):
        bash = dict(card("CARD.BASH"), removable=True)
        player = dict(potions=[], potion_slots=2, relics=[], gold=100, deck=[bash])
        state = dict(decision="shop", player=player, card_removal_cost=75, potions=[], relics=[],
                     cards=[dict(bash, index=0, is_stocked=True, cost=75, card_cost=bash["cost"])])
        following = dict(state=dict(decision="card_select", cards=[bash]),
                         move=runs.action("select_cards", indices="0"))
        _, items, removal = runs.menu(dict(state=state, move=runs.action("remove_card")), following, {})
        _, _, sale = runs.menu(dict(state=state, move=runs.action("buy_card", card_index=0)), None, {})
        self.assertEqual(items, [runs.SKIP, sale, removal])
        self.assertEqual(sale[1:], removal[1:])
        self.assertEqual((sale[0], removal[0]), ("buy_card", "remove_card"))

    def test_choose_by_room_and_counts(self):
        rooms = {(2, 2): ("?", ((1, 1),)), (2, 3): ("?", ((0, 1),))}
        step = dict(state=dict(decision="map_select"), move=runs.action("select_map_node", row=2, col=3))
        kind, offers, selected = runs.menu(step, None, rooms)
        self.assertEqual(kind, "map")
        self.assertEqual(selected, (("?", ((0, 1),)), 0))
        self.assertNotEqual(offers[0], offers[1])

    def test_pick_between_enchanted_and_plain_copies(self):
        cards = [dict(card("defend"), enchantment="SOWN"), card("defend"), card("defend")]
        state = dict(cards=cards, min_select=1, max_select=1)
        pick, = runs.picks(state, runs.action("select_cards", indices="2"))
        self.assertEqual(len(pick[1]), 2)
        self.assertEqual(pick[2], pick[1][1])
        self.assertNotEqual(pick[2], pick[1][0])

    def test_map_disagreement_points_to_the_prompt(self):
        boss = dict(row=2, col=0, type="Boss")
        graph = dict(current_coord=dict(row=0, col=0), boss=boss,
                     rows=[[dict(row=1, col=0, type="Monster", children=[boss])]])
        state = dict(decision="map_select", player=dict(relics=[]),
                     choices=[dict(row=1, col=0, type="Shop")])
        run = dict(map=graph, steps=[dict(state=state, map=graph)])
        with self.assertRaises(runs.MapMismatch) as error:
            list(runs.decisions(run, ["monster", "shop", "boss"]))
        self.assertEqual(error.exception.step, 0)
        self.assertEqual(error.exception.args[0], "get_map rooms")

    def test_chest_skip_and_pick_have_distinct_commands(self):
        from compare_policy import actions
        state = dict(decision="treasure", relics=["A", "B"])
        kind, offers, commands = actions(state, {})
        self.assertEqual(kind, "treasure")
        self.assertEqual(len(offers), 3)
        self.assertEqual(commands[runs.SKIP], (dict(cmd="treasure", index=-1), None))
        for i, relic in enumerate(state["relics"]):
            move, _ = commands[runs.option("relic", relic=relic)]
            self.assertEqual(move["index"], i)
            self.assertEqual(runs.menu(dict(state=state, move=move), None, {})[-1], offers[i])

    def test_ancient_uses_relic_class_for_key(self):
        item = dict(text_key="DARV.pages.INITIAL.options.SNECKO_EYE",
                    relic="SNECKO_EYE", relic_class="SneckoEye", vars={}, description="", is_locked=False)
        self.assertEqual(runs.event_option(dict(event="DARV"), item),
                         runs.option("event_option", runs.option_key("SneckoEye"), relic="SNECKO_EYE"))

    def test_trial_verdict_depends_on_the_defendant(self):
        item = dict(text_key="TRIAL.pages.NOBLE.options.INNOCENT", description="Obtain 300 Gold.",
                    is_locked=False, vars={}, relic=None)
        value = runs.event_option(dict(event="TRIAL"), item)
        self.assertEqual(value, runs.option("event_option", runs.option_key("NOBLE_INNOCENT"),
                                            amounts=(300, 0, 0)))
        item["text_key"] = "TRIAL.pages.MERCHANT.options.INNOCENT"
        self.assertEqual(runs.button("TRIAL", item), "MERCHANT_INNOCENT")

    def test_ancient_sees_new_map(self):
        def graph(kind):
            boss = dict(row=2, col=1, type="Boss")
            return dict(current_coord=dict(row=0, col=1), boss=boss,
                        rows=[[dict(row=1, col=1, type=kind, children=[boss])]])

        options = [dict(text_key=f"DARV.pages.INITIAL.options.{k}", description="",
                        vars={}, is_locked=False, relic=k, relic_class=k.title()) for k in ("A", "B")]
        event = dict(decision="event_choice", context=dict(act=2),
                     player=dict(relics=[]), event="DARV", options=options)
        step = dict(state=event, move=runs.action("choose_option", option_index=0), map=graph("Shop"))
        run = dict(map=graph("Monster"), steps=[step], result={"won": True})
        prompt, = runs.decisions(run, ["monster", "shop", "boss"])
        self.assertEqual(prompt[1][1, 1], ("shop", ((0, 0), (0, 0), (1, 1))))

    def test_compressed_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "0000.json.gz"
            run = dict(seed="acts-0", result=None, error="timeout", steps=[])
            runs.save(path, run)
            self.assertEqual(runs.load(path), run)
            with redirect_stdout(io.StringIO()) as out:
                runs.compare([path], path.parent, acts=3)
            self.assertIn("errors=1 finished=0 matched=0/1", out.getvalue())

    def test_canceling_a_pick_does_not_allow_half_the_minimum(self):
        cards = [card("a"), card("b"), card("c")]
        state = dict(decision="card_select", cards=cards, min_select=2, max_select=2, cancelable=True)
        cancel, = runs.picks(state, runs.action("skip_select"))
        self.assertEqual(cancel[2:], (runs.SKIP, (2, 2)))
        first, second = runs.picks(state, runs.action("select_cards", indices="1,2"))
        self.assertIn(runs.SKIP, first[1])
        self.assertNotIn(runs.SKIP, second[1])
        self.assertEqual(first[-1], (2, 2))
        move = runs.random_move(state, random.Random(1))
        self.assertEqual(move, runs.action("skip_select"))

    def test_different_offhand_amount_cannot_replay_as_first_copy(self):
        cards = [dict(card("a"), enchantment_id="GOOPY", enchantment_amount=i) for i in (5, 6)]
        state = dict(decision="card_select", hand=[], cards=cards, min_select=1, max_select=1)
        pick, = runs.picks(state, runs.action("select_cards", indices="1"))
        self.assertNotIn(pick[2], pick[1])
        self.assertEqual(pick[2], ("unoffered pick", runs.face(cards[1])))
        for i in range(5):
            self.assertEqual(runs.random_move(state, random.Random(i))["args"]["indices"], "0")

    def test_card_reward_alternatives_are_named(self):
        from compare_policy import actions
        state = dict(decision="card_reward", cards=[dict(card("a"), index=0)],
                     can_skip=True, alternatives=["SACRIFICE", "REROLL"])
        _, items, commands = actions(state, {})
        self.assertIn(runs.SKIP, commands)
        self.assertEqual(len(items), 4)
        for key in state["alternatives"]:
            label = runs.option("reward_alternative", runs.option_key(key))
            move, _ = commands[label]
            self.assertEqual(move, dict(cmd="alternative", key=key))
            self.assertEqual(runs.menu(dict(state=state, move=move), None, {})[2], label)
