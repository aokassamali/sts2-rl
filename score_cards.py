"""Estimate win probability per extra card using only train_combat's training stream.

    taskset -c 0 python score_cards.py
"""
from itertools import islice
import json
from pathlib import Path
import time

import numpy as np
import torch

from sts2rl.agents.fight_net import best_moves, load_fighter
from sts2rl.decks import STARTER, practice_cards
from sts2rl.sim import FightSim
from train_combat import all_groups, MAX_CARDS, training_fights


PER_GROUP = 2000
OUTPUT = Path(__file__).parent / "sts2rl/agents/card_scores.json"


def fit(counts, won, encounters, ridge=100):
    """Ridge regression in probability units. Each encounter gets its own intercept."""
    x, y = counts.astype(float), won.astype(float)
    for name in np.unique(encounters):
        rows = encounters == name
        x[rows] -= x[rows].mean(0)
        y[rows] -= y[rows].mean()
    return np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)


def main():
    torch.set_num_threads(1)
    groups = all_groups()
    # Keep the training deck, seed and opponent together, even for groups we skip.
    with FightSim(groups, slots=1) as sim:
        cards = practice_cards(sim.ironclad)
    stream = training_fights(groups, cards, first=0)
    fights = [f for f in islice(stream, PER_GROUP * len(groups)) if f[0].endswith(("_BOSS", "_ELITE"))]
    counts = np.zeros((len(fights), len(cards)), dtype=int)
    column = {card: j for j, card in enumerate(cards)}
    for i, (_, _, _, deck) in enumerate(fights):
        for card in deck[len(STARTER):]:
            counts[i, column[card]] += 1

    start = time.monotonic()
    won = np.zeros(len(fights), dtype=bool)
    valid = np.ones(len(fights), dtype=bool)
    finished = choices = cutoffs = 0
    with FightSim(groups, fights=fights, slots=96, max_cards=MAX_CARDS) as sim:
        net = load_fighter(sim)
        obs = sim.reset()
        while finished < len(fights):
            mask = obs.moves[2]
            moves = mask.long().argmax(1)
            rows = (mask.sum(1) > 1).nonzero().flatten()
            if len(rows):
                moves[rows] = best_moves(net, obs, rows)
            obs, results = sim.step(moves)
            for r in results:
                if not r or not r.ended:
                    continue
                if r.error:
                    print(r.error, flush=True)
                    valid[r.number] = False
                won[r.number] = r.outcome == 1 and r.turns <= 150
                cutoffs += r.outcome == 3 or r.turns > 150
                choices += r.decisions
                finished += 1
                if finished % 1000 == 0:
                    print(f"{finished}/{len(fights)} decisions={choices} cutoffs={cutoffs} "
                          f"elapsed={time.monotonic()-start:.1f}s", flush=True)

    encounters = np.array([f[0] for f in fights])
    # Stoke can generate more than 40 different pile cards. An overflow is
    # a simulator error, never evidence that this deck lost.
    counts, won, encounters = counts[valid], won[valid], encounters[valid]
    print("Fitted fights", len(won), "errors excluded", int((~valid).sum()))
    scores = fit(counts, won, encounters)
    for name in np.unique(encounters):
        print(name, int(won[encounters == name].sum()), "/", int((encounters == name).sum()))
    print("Extra copies per card", counts.sum(0).min(), "to", counts.sum(0).max())
    OUTPUT.write_text(json.dumps(dict(zip(cards, scores.round(6).tolist())), indent=2) + "\n")


if __name__ == "__main__":
    main()
