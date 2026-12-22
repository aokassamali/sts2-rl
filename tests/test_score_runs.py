"""Milestone 3. Never use the held-out run seeds here."""
from dataclasses import replace
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from score_cards import fit
from score_runs import play
from sts2rl.agents.baseline import Baseline
from sts2rl.agents.fight_net import CHECKPOINT, load_fighter
from sts2rl.agents.rules import Rules, STRIKE
from sts2rl.decks import practice_cards, random_deck
from sts2rl.sim import BENCH, FightSim, RunSim


class RuleTests(unittest.TestCase):
    scores = {"CARD.A": -.01, "CARD.B": .08, "CARD.C": .12}

    def choose(self, kind, menu, hp=.8, bought=False, **options):
        rules = replace(Rules(), **options)
        return rules.choose(kind, menu, hp, self.scores, random.Random(0), bought)

    def test_potion_timing_and_target(self):
        use = Rules(potion_below=.3).potion
        targets = {3: 16, 4: 70, 5: 0}
        self.assertEqual(use(.9, 1, True, targets), 4)
        self.assertIsNone(use(.9, 2, True, targets))
        self.assertIsNone(use(.3, 1, False, targets))
        self.assertEqual(use(.2, 4, False, {5: 0}), 5)
        self.assertIsNone(use(.2, 4, False, {}))

    def test_reward(self):
        menu = {0: "skip", 1: "CARD.A", 2: "CARD.C", 3: "CARD.B"}
        self.assertEqual(self.choose("card_reward", menu), 2)
        self.assertEqual(self.choose("card_reward", menu, min_score=.12), 0)
        self.assertEqual(self.choose("card_reward", {0: "skip", 1: "CARD.UNKNOWN"}), 0)

    def test_rest(self):
        menu = {1: "heal", 2: "CARD.A", 3: "CARD.B"}
        self.assertEqual(self.choose("rest", menu, .39, heal_below=.4), 1)
        self.assertEqual(self.choose("rest", menu, .40, heal_below=.4), 3)
        self.assertEqual(self.choose("rest", {1: "lift", 2: "CARD.B"}, .1), 2)
        self.assertEqual(self.choose("rest", menu, first_upgrade=True), 2)

    def test_shop(self):
        menu = {0: "skip", 1: "CARD.B", 2: "relic", 3: "remove_strike", 4: "remove"}
        self.assertEqual(self.choose("shop", menu), 3)
        del menu[3], menu[4]
        self.assertEqual(self.choose("shop", menu), 1)
        self.assertEqual(self.choose("shop", menu, bought=True), 2)
        self.assertEqual(self.choose("shop", {0: "skip", 1: "potion"}), 0)
        self.assertEqual(self.choose("shop", {0: "skip", 1: "CARD.A"}, buy_any=True), 1)

    def test_map(self):
        menu = {1: "monster", 2: "rest_site", 3: "elite"}
        self.assertEqual(self.choose("map", menu, seek_elites=False), 2)
        self.assertEqual(self.choose("map", menu, seek_elites=True), 3)

    def test_events_and_neow(self):
        opts = {1: "event_option", 2: "event_option"}
        self.assertEqual(self.choose("event", opts, random_events=False), 1)
        self.assertEqual(self.choose("event", opts, random_events=True), 2)
        self.assertEqual(self.choose("neow", opts, random_neow=False), 1)
        self.assertEqual(self.choose("neow", opts, random_neow=True), 2)

    def test_treasure_extra_rewards_and_picks(self):
        for kind in ("treasure", "other_reward"):
            self.assertEqual(self.choose(kind, {0: "skip", 1: "relic"}), 1)
        self.assertEqual(self.choose("card_pick", {1: "CARD.B", 2: STRIKE}), 2)
        self.assertEqual(self.choose("card_pick", {1: "card_bundle", 2: "card_bundle"}), 1)

    def test_extra_copy_effect_with_different_enemy_baselines(self):
        counts = np.array([[0], [1], [2], [3]])
        y = np.array([.5, .6, .1, .2])
        beta = fit(counts, y, np.array(["easy", "easy", "hard", "hard"]), ridge=0)
        self.assertAlmostEqual(beta[0], .1)

    def test_vocabulary_change_stops_play(self):
        class Sim:
            card_vocab = {"card": {"A": 2, "B": 3}}
            enemy_vocab = {}

        saved = dict(vocabs=dict(cards={"card": {"A": 3, "B": 2}}, enemies={}))
        with patch("torch.load", return_value=saved), self.assertRaisesRegex(RuntimeError, "vocabularies"):
            load_fighter(Sim())


@unittest.skipUnless(BENCH.is_file() and CHECKPOINT.is_file(), "Needs Sts2Bench and show-6")
class ScoreTests(unittest.TestCase):
    def test_shop_uses_zone_even_for_identical_cards(self):
        with RunSim([0], slots=1) as sim:
            player = Baseline(sim, False, Rules())
            obs = sim.reset()
            obs.cards[0][0, :3] = torch.tensor([sim.card_vocab["card"][s] for s in ("CARD.BASH", STRIKE, "CARD.BASH")])
            obs.run["card_prices"][0, :3] = 75
            obs.zone[0, :3] = torch.tensor([3, 3, 2])
            self.assertEqual(player.menu(obs, 0, range(4), [0, 1, 2, 3]),
                             {0: "skip", 1: "remove", 2: "remove_strike", 3: "CARD.BASH"})

    @torch.inference_mode()
    def test_fight_moves_match_raw_network(self):
        with RunSim([], slots=1) as sim:
            player = Baseline(sim, True, Rules(potion_below=0))
            groups, cards = sim.encounters, practice_cards(sim.ironclad)
            kinds = sim.run_vocab["choice"]
        fights = [(g, f"parity-{i}", 80, random_deck(i, cards)) for i, g in enumerate(groups)]
        fights.append(("NIBBITS_NORMAL", "picks", 80, ["CARD.HEADBUTT"] * 10))
        seeds = [f[1] for f in fights]
        finished = picks = 0
        with FightSim(groups, slots=len(fights), max_cards=32, fights=fights) as sim:
            obs = sim.reset()
            while finished < len(fights):
                self.assertFalse((obs.zone == 3).any())
                expected = player.net(obs)[0].argmax(1)
                # Simulate a legal potion appended to ordinary combat menus.
                # It is out of range for CombatNet, even on rows it won't choose.
                pos, aim, mask = (a.clone() for a in obs.moves)
                for i, name in enumerate(groups):
                    if name.endswith("_NORMAL") and not obs.choosing[i] and seeds[i]:
                        pos[i, -1], mask[i, -1] = 42, True
                kind = torch.where(obs.choosing, kinds["card_pick"], kinds["fight"])
                picks += int(obs.choosing.sum())
                actual = player(replace(obs, moves=(pos, aim, mask), run={"choice": kind}), seeds)
                np.testing.assert_array_equal(actual, expected.numpy())
                obs, results = sim.step(actual)
                for i, r in enumerate(results):
                    if r and r.ended:
                        self.assertFalse(r.error)
                        seeds[i] = None
                        finished += 1
        self.assertGreater(picks, 0)

    def test_repeat_even_when_slots_change(self):
        seeds = ["repeat-0", "repeat-1", "repeat-2"]

        def player(sim):
            return Baseline(sim, True, Rules(random_events=True))

        self.assertEqual(play(seeds, player, slots=2), play(seeds, player, slots=3))

    def test_cutoffs_are_losses(self):
        def random_player(sim):
            return Baseline(sim, False, None)

        for limit, reason in [({"max_decisions": 1}, "choices"), ({"max_rounds": 0}, "rounds")]:
            run, = play(["limits-0"], random_player, **limit)
            self.assertEqual(run.cutoff, reason)
            self.assertFalse(run.won)
