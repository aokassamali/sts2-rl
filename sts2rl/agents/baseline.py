"""Combine independent fight and between-fight players for score_runs.py."""
import json
from pathlib import Path
import random

import numpy as np
import torch

from sts2rl.agents.fight_net import best_moves, load_fighter
from sts2rl.agents.rules import STRIKE


SCORES = Path(__file__).with_name("card_scores.json")
# RunSim shows the monsters, but no room type for the current fight.
ELITES = ("BYGONE_EFFIGY", "BYRDONIS", "PHROG_PARASITE", "WRIGGLER", "PHANTASMAL_GARDENER",
          "SKULKING_COLONY", "TERROR_EEL")


def elite_ids(sim):
    return {sim.enemy_vocab["enemy"]["MONSTER." + e] for e in ELITES}


def menu_offsets(obs):
    enemies = obs.enemies["enemy_ids"].shape[1]
    first_room = 1 + obs.cards[0].shape[1] + enemies + 3 + obs.run["potion_ids"].shape[1]
    return first_room, first_room + obs.run["room_types"].shape[1]


class Baseline:
    def __init__(self, sim, network, rules):
        self.net = load_fighter(sim) if network else None
        self.rules = rules  # None means random, including whether to use a potion.
        self.scores = json.loads(SCORES.read_text()) if rules else {}
        self.labels = {k: list(v) for k, v in (sim.card_vocab | sim.run_vocab).items()}
        self.elites = elite_ids(sim)
        self.neow = sim.run_vocab["event"]["EVENT.NEOW"]
        self.rng = {}
        self.bought = {}

    def menu(self, obs, row, moves, positions):
        run = obs.run
        cards = obs.cards[0].shape[1]
        first_room, first_option = menu_offsets(obs)
        menu = {}
        for i in moves:
            p = positions[i]
            if p == 0:
                menu[i] = "skip"
            elif p <= cards:
                card = self.labels["card"][obs.cards[0][row, p-1]]
                if obs.zone[row, p-1] == 3:
                    menu[i] = "remove_strike" if card == STRIKE else "remove"
                else:
                    menu[i] = card
            elif p < first_option:
                menu[i] = self.labels["room_type"][run["room_types"][row, p-first_room]]
            else:
                menu[i] = self.labels["option_kind"][run["option_kinds"][row, p-first_option]]
        return menu

    def __call__(self, obs, seeds):
        pos, target, mask = (t.numpy() for t in obs.moves)
        enemies = obs.enemies["enemy_ids"].numpy()
        enemy_hp = obs.enemies["enemy_stats"].numpy()[:, :, 0]
        cards = obs.cards[0].shape[1]
        stats = obs.player[0].numpy()
        result = mask.argmax(1)
        network_rows = []
        for row, code in enumerate(obs.run["choice"].tolist()):
            seed = seeds[row]
            if seed is None or not code:
                continue
            if seed not in self.rng:
                self.rng[seed] = random.Random(seed)
            rng = self.rng[seed]
            kind = self.labels["choice"][code]
            moves = np.flatnonzero(mask[row]).tolist()
            if len(moves) == 1:
                continue
            hp = round(stats[row, 0] * 100) / max(1, round(stats[row, 1] * 100))
            floor = round(stats[row, 11] * 50)
            if kind == "fight" or (kind == "card_pick" and (stats[row, 8] or enemies[row].any())):
                # Potion moves follow all card moves. Uniform play samples
                # the entire menu, preserving the same chance of potion use
                # when a network replaces just the random card player.
                if self.rules is None:
                    move = rng.choice(moves)
                    if not self.net or pos[row, move] > cards:
                        result[row] = move
                        continue
                elif pos[row, moves[-1]] > cards:
                    hard = floor == 17 or not self.elites.isdisjoint(enemies[row])
                    potions = {i: enemy_hp[row, target[row, i]-cards-1] if target[row, i] else 0
                               for i in moves if pos[row, i] > cards}
                    use = self.rules.potion(hp, round(stats[row, 8] * 10), hard, potions)
                    if use:
                        result[row] = use
                        continue
                if self.net:
                    network_rows.append(row)
                else:
                    result[row] = rng.choice([i for i in moves if pos[row, i] <= cards])
            elif self.rules is None:
                result[row] = rng.choice(moves)
            else:
                if kind == "event" and obs.run["event"][row] == self.neow:
                    kind = "neow"
                menu = self.menu(obs, row, moves, pos[row])
                move = self.rules.choose(kind, menu, hp, self.scores, rng, self.bought.get(seed) == floor)
                if kind == "shop" and menu[move].startswith("CARD."):
                    self.bought[seed] = floor
                result[row] = move
        if network_rows:
            result[network_rows] = best_moves(self.net, obs, torch.tensor(network_rows)).numpy()
        return result
