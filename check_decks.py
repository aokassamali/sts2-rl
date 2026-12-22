"""Check Ironclad cards in the fight server against the real game.

    check_decks.py record 400     play real fights with random decks (sts2-cli, about 3 s each)
    check_decks.py compare        replay them in the fight server and compare every decision

Decks are the starting deck plus random unupgraded Ironclad cards. Half the fights start at
999 HP so they last long enough to see more cards.
"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import re
import sys

import numpy as np

from compare_sims import first_difference, power_names, real_state
from sts2rl.agents.random_agent import legal_combat_moves
from sts2rl.client import open_engine


ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "results/accuracy_decks"
POOL = ROOT / "third_party/sts2-sim/src/Sts2Sim.Core/Models/CardPools/IroncladCardPool.cs"
STARTER = ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4 + ["BASH"]
# After an X-cost card is played, sts2-cli keeps showing the energy it used as its cost.
X_COST = ("CARD.WHIRLWIND", "CARD.CASCADE")
EFFECTS = ("damage", "block", "cards", "energy", "stars")
MAX_DECISIONS = 300


def ironclad_cards():
    """Every Ironclad card outside the starting deck, without multiplayer-only cards."""
    listed = POOL.read_text().split("OfficialCardTypes")[1].split("];")[0]
    cards = []
    for name in re.findall(r"typeof\((\w+)\)", listed):
        source = (POOL.parents[1] / f"Cards/{name}.cs").read_text()
        key = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name).upper()
        if key not in STARTER and "IsMultiplayerOnly => true" not in source:
            cards.append(key)
    return cards


def full_state(state):
    # Keep the numbers the card encoder reads as well.
    saved = real_state(state)
    for card, raw in zip(saved["hand"], state["hand"]):
        card["effects"] = {k: v for k, v in (raw["stats"] or {}).items() if k in EFFECTS}
    return saved


def record(number, groups, cards):
    rng = random.Random(f"deck:{number}")
    hp = 80 if number % 2 else 999
    deck = STARTER + rng.sample(cards, 12)
    fight = dict(encounter=groups[number % len(groups)], seed=f"deck-{number}", hp=hp, deck=deck,
                 steps=[], result=None)
    try:
        with open_engine() as send:
            send(dict(cmd="start_run", character="Ironclad", ascension=0, seed=fight["seed"], lang="en"))
            send(dict(cmd="set_player", hp=hp, max_hp=hp, deck=deck))
            state = send(dict(cmd="enter_room", type="combat", encounter=fight["encounter"]))
            while (kind := state["decision"]) in ("combat_play", "card_select"):
                if len(fight["steps"]) == MAX_DECISIONS:
                    fight["cut_off"] = True
                    return fight
                if kind == "combat_play":
                    moves = legal_combat_moves(state)
                    # Mostly play cards. Purely random play ends most turns early.
                    move = rng.choice(moves[1:] if len(moves) > 1 and rng.random() < 0.95 else moves)
                    fight["steps"].append(dict(state=full_state(state), move=move))
                else:
                    offered = [dict(id=c["id"], upgraded=c["upgraded"]) for c in state["cards"]]
                    low, high = state["min_select"], min(state["max_select"], len(offered))
                    picks = rng.sample(range(len(offered)), rng.randint(low, high))
                    fight["steps"].append(dict(offered=offered, low=low, high=high, picks=picks))
                    move = dict(cmd="action", action="skip_select")
                    if picks:
                        move = dict(cmd="action", action="select_cards",
                                    args=dict(indices=",".join(map(str, picks))))
                state = send(move)
            if kind not in ("game_over", "card_reward", "map_select"):
                raise RuntimeError(f"Unexpected decision {kind}")
            fight["result"] = dict(won=state["victory"] if kind == "game_over" else True,
                                   hp=state["player"]["hp"], max_hp=state["player"]["max_hp"])
    except Exception as error:
        fight["error"] = f"{type(error).__name__}: {str(error)[:600]}"
    return fight


def hand_effects(obs, labels, count):
    ids, amounts = obs.cards[4][0].tolist(), obs.cards[5][0].tolist()
    return [{labels["effect"][i]: int(a) for i, a in zip(*row) if i and a}
            for row in list(zip(ids, amounts))[:count]]


def choose(sim, obs, step, labels):
    """Make the recorded picks. Return the next observation, or what differed."""
    if not obs.choosing[0]:
        return None, None, "the server offered no choice"
    cards, _, mask = (x[0].tolist() for x in obs.moves)
    rows = [c - 1 for c, legal in zip(cards, mask) if legal and c]
    ids, upgraded = obs.cards[0][0].tolist(), obs.cards[3][0, :, 1].tolist()
    shown = [(labels["card"][ids[r]], bool(upgraded[r])) for r in rows]
    offered = [(c["id"], c["upgraded"]) for c in step["offered"]]
    if sorted(shown) != sorted(offered):
        return None, None, f"offered real={sorted(offered)} sim={sorted(shown)}"
    low, high = obs.picks[0].tolist()
    if (low, min(high, len(rows))) != (step["low"], step["high"]):
        return None, None, f"picks allowed real={step['low']}-{step['high']} sim={low}-{high}"
    # Identical cards keep their order in both lists.
    where = defaultdict(list)
    for card, row in zip(shown, rows):
        where[card].append(row)
    places = [where[card].pop(0) for card in offered]
    for pick in step["picks"]:
        cards, _, mask = (x[0].tolist() for x in obs.moves)
        move, = [i for i, (c, legal) in enumerate(zip(cards, mask)) if legal and c == places[pick] + 1]
        obs, (result,) = sim.step([move])
    if len(step["picks"]) < high:
        obs, (result,) = sim.step([0])
    return obs, result, None


def replay(sim, obs, fight, labels, names):
    """Return the next fight's observation, or the first difference and where it was."""
    from check_sim import move_index, state
    result = None
    for number, step in enumerate(fight["steps"]):
        if result and result.ended:
            return None, (number, "the server's fight ended early")
        if "offered" in step:
            obs, result, problem = choose(sim, obs, step, labels)
            if problem:
                return None, (number, "choice: " + problem)
            continue
        if obs.choosing[0]:
            return None, (number, "choice: the real game offered none")
        saved = dict(step["state"], hand=[dict(c, cost=0) if c["id"] in X_COST else dict(c)
                                          for c in step["state"]["hand"]])
        # The server sends HP as 32-bit floats, which can't hold 999,999,999 exactly.
        saved["enemies"] = [dict(e, hp=int(np.float32(e["hp"])), max_hp=int(np.float32(e["max_hp"])))
                            for e in saved["enemies"]]
        effects = [{k: v for k, v in c.pop("effects").items() if v} for c in saved["hand"]]
        actual = state(obs, labels, names)
        difference = first_difference({k: saved[k] for k in actual}, actual)
        if difference:
            return None, (number, "%s: real=%s sim=%s" % difference)
        shown = hand_effects(obs, labels, len(effects))
        for card, real, sim_effects in zip(saved["hand"], effects, shown):
            if real != sim_effects:
                return None, (number, f"card numbers: {card['id']} real={real} sim={sim_effects}")
        obs, (result,) = sim.step([move_index(obs, step["move"])])
    if fight["result"]:
        # Elites hand out a relic right after the fight, and some raise HP and max HP by the
        # same amount. So compare the HP missing, not the HP left.
        real = fight["result"]
        expected = real["won"], real.get("max_hp", result.max_hp) - real["hp"]
        if result.outcome not in (1, 2) or expected != (result.outcome == 1, result.max_hp - result.hp):
            return None, (len(fight["steps"]), f"result: real={fight['result']} sim={result}")
        return obs, None
    return None, None   # Cut off in the recording, so the server's fight is still running.


def last_card(fight, number):
    for step in reversed(fight["steps"][:number]):
        if "state" in step and step["move"]["action"] == "play_card":
            return step["state"]["hand"][step["move"]["args"]["card_index"]]["id"]
    return "no card yet"


def compare():
    from sts2rl.sim import FightSim
    fights = [json.loads(p.read_text()) for p in sorted(FOLDER.glob("*.json"))]
    errors = [f for f in fights if f.get("error")]
    fights = [f for f in fights if not f.get("error")]
    # sts2-cli shows the raw key for powers without a title.
    names = defaultdict(str, power_names())
    names.update({p: names.get(p, p + ".title") for f in fights for s in f["steps"] if "state" in s
                  for q in s["state"]["player"]["powers"] if q["name"].endswith(".title")
                  for p in [q["name"].removesuffix(".title")]})
    played, blamed = Counter(), defaultdict(list)
    decisions = at = 0
    while at < len(fights):
        queue = ((f["encounter"], f["seed"], f["hp"], ["CARD." + c for c in f["deck"]]) for f in fights[at:])
        with FightSim([], slots=1, fights=queue, max_cards=48) as sim:
            labels = {k: list(v) for k, v in (sim.card_vocab | sim.enemy_vocab).items()}
            obs = sim.reset()
            while obs is not None and at < len(fights):
                fight = fights[at]
                at += 1
                obs, problem = replay(sim, obs, fight, labels, names)
                end = problem[0] if problem else len(fight["steps"])
                decisions += end
                played.update({last_card(fight, i + 1) for i in range(end)
                               if fight["steps"][i].get("move", {}).get("action") == "play_card"})
                if problem:
                    card = last_card(fight, problem[0])
                    blamed[card].append(f"{fight['encounter']} {fight['seed']} step {problem[0]} {problem[1]}")
    wrong = sum(map(len, blamed.values()))
    print(f"real fights={len(fights) + len(errors)} real-game errors={len(errors)} "
          f"matched={len(fights) - wrong}/{len(fights)} decisions={decisions}")
    for error in Counter(re.sub(r"\d+", "#", f["error"])[:160] for f in errors).most_common(8):
        print("real-game error", error)
    pool = {"CARD." + c for c in ironclad_cards()}
    print(f"cards played={len(pool & set(played))}/{len(pool)} fewest fights="
          f"{sorted((played[c], c[5:]) for c in pool)[:8]}")
    for card, problems in sorted(blamed.items(), key=lambda x: -len(x[1])):
        print(f"\n{card}: {len(problems)} of {played[card]} fights")
        for problem in problems[:3]:
            print("  ", problem[:400])


def main():
    if sys.argv[1:] == ["compare"]:
        compare()
    elif sys.argv[1] == "record":
        from train_combat import all_groups
        # sts2-cli crashes on Phantasmal Gardeners. Its Godot stand-in has no Mathf.Log.
        groups = [g for g in all_groups() if g != "PHANTASMAL_GARDENERS_ELITE"]
        cards = ironclad_cards()
        FOLDER.mkdir(parents=True, exist_ok=True)
        # "record 400 1/2" records every second fight, so two processes can share the work.
        part, parts = map(int, sys.argv[3].split("/")) if len(sys.argv) > 3 else (1, 1)
        for number in range(part - 1, int(sys.argv[2]), parts):
            path = FOLDER / f"{number:04}.json"
            if not path.exists():
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(record(number, groups, cards)))
                temp.replace(path)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
