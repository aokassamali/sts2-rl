"""Check Ironclad A0 runs against the real game, one CPU and one engine at a time.

    compare_runs.py record 200    resume until 200 runs finish (including deaths)
    compare_runs.py compare       replay the recordings through RunSim
    compare_runs.py compare old   replay the previous 200 normal-flow recordings
    compare_runs.py record 200 --acts 3   high-HP runs through Glory
    compare_runs.py compare --acts 3      add --fresh to either command for a new set

RunObserver restores the normal game's act selection, shop rolls and reward flow.
"""
from collections import Counter, defaultdict
import gzip
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

from compare_sims import first_difference, fields, power_names, real_state
from sts2rl.agents.random_agent import legal_combat_moves
from sts2rl.agents.run_agent import action, potion_moves, shop_moves
from sts2rl.client import open_engine


ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "results/accuracy_runs"
OBSERVER = ROOT / "sim/RunObserver"
DLL = OBSERVER / "bin/Release/net9.0/RunObserver.dll"
HUGE = 99_999
ACTS = ROOT / "results/accuracy_acts"


def build_observer():
    # Compile only our reader. Reference the existing binaries. No package feeds.
    dotnet = shutil.which("dotnet") or str(Path.home() / ".dotnet/dotnet")
    subprocess.run([dotnet, "build", str(OBSERVER), "-c", "Release", "-m:1",
                    "-p:NuGetAudit=false", f"-p:RestoreSources={OBSERVER}",
                    "-p:UseSharedCompilation=false", "--nologo"], check=True)


def fight_moves(state):
    usable = [p for p in state["player"]["potions"] if p["usable"]]
    filtered = dict(state, player=dict(state["player"], potions=usable))
    moves = legal_combat_moves(state) + potion_moves(filtered)
    return [m for m in moves if "target_index" not in m.get("args", {})
            or state["hittable"][m["args"]["target_index"]]]


def stock(state):
    p = state["player"]
    full = len(p["potions"]) == p["potion_slots"] or any(r["id"] == "SOZU" for r in p["relics"])
    return [m for m in shop_moves(state) if not (full and m["action"] == "buy_potion")]


def enchantment(card):
    # The CLI hand has localized names (e.g. "Royally Approved"). The
    # observer supplies IDs on the deck, rewards and selection screens.
    return card.get("enchantment_id") or (card.get("enchantment") or "").upper().replace(" ", "_")


def face(card):
    return card["id"], card["upgraded"], enchantment(card), card.get("enchantment_amount")


def random_move(state, rng):
    kind = state["decision"]
    if kind == "combat_play":
        moves = fight_moves(state)
        if len(moves) == 1 or rng.random() >= .95:
            return moves[0]
        return rng.choice(moves[1:])
    if kind == "map_select":
        point = rng.choice(state["choices"])
        return action("select_map_node", **fields(point, "row", "col"))
    if kind in ("event_choice", "rest_site"):
        enabled = [o for o in state["options"] if o.get("is_enabled", True) and not o.get("is_locked")]
        return action("choose_option", option_index=rng.choice(enabled)["index"])
    if kind == "treasure":
        return dict(cmd="treasure", index=rng.randrange(-1, len(state["relics"])))
    if kind == "shop":
        return rng.choice(stock(state))
    if kind == "card_reward":
        moves = [action("select_card_reward", card_index=c["index"]) for c in state["cards"]]
        if state["can_skip"]:
            moves.append(action("skip_card_reward"))
        moves.extend(dict(cmd="alternative", key=k) for k in state.get("alternatives", []))
        return rng.choice(moves)
    if kind == "card_select":
        n = len(state["cards"])
        low, high = min(n, state["min_select"]), min(n, state["max_select"])
        # Cancel is a separate button. It never allows submitting a partial pick.
        count = rng.randint(low - int(low > 0 and state.get("cancelable", False)), high)
        if count < low:
            return action("skip_select")
        if not count:
            return action("skip_select")
        # Run and CombatView offer only the first remaining copy outside
        # the hand. Choosing a different Strike can change a later draw.
        cards = state["cards"]
        picks = []
        for i in rng.sample(range(n), count):
            if cards[i]["hand_index"] < 0:
                # CombatView groups by enchantment ID, Run by ID and amount.
                width = 3 if "hand" in state else 4
                i = next(j for j, c in enumerate(cards) if c["hand_index"] < 0
                         and face(c)[:width] == face(cards[i])[:width]
                         and c["cost"] == cards[i]["cost"] and j not in picks)
            picks.append(i)
        return action("select_cards", indices=",".join(map(str, picks)))
    if kind == "bundle_select":
        return action("select_bundle", bundle_index=rng.choice(state["bundles"])["index"])
    raise ValueError(f"Unexpected decision {kind}")


def compact(state):
    # Omit repeated localized prose and hypothetical upgrades. Keep the live stats.
    for items in (state["player"]["deck"], state["player"]["potions"], state.get("hand", [])):
        for item in items:
            for key in ("name", "description", "after_upgrade", "damage_by_target"):
                item.pop(key, None)
    return state


def record(number, cohort=None):
    seed = f"{cohort or 'run'}-{number}"
    rng = random.Random(seed if cohort else f"act1:{number}")
    hp = HUGE if cohort or number % 2 == 0 else 0
    run = dict(seed=seed, hp=hp, steps=[], result=None)
    last_act = 3 if cohort else 1
    try:
        with open_engine(DLL) as send:
            state = send(dict(cmd="start_run", character="Ironclad", ascension=0,
                              seed=run["seed"], lang="en"))
            if hp:
                player = send(dict(cmd="set_player", hp=hp, max_hp=hp))["player"]
                diff = first_difference(dict(state["player"], hp=hp, max_hp=hp), player)
                if diff:
                    raise ValueError(f"set_player changed {diff}")
                state["player"] = player
            run["map"] = send(dict(cmd="get_map"))
            act = 1
            while True:
                kind, ctx = state["decision"], state["context"]
                if ctx["act"] > last_act:
                    raise RuntimeError(f"Left Act 1 before the boss result: {ctx}")
                # Only the final boss ends a run before claiming its rewards.
                if kind == "game_over" or (ctx["act"] == last_act and ctx["room_type"] == "Boss" and
                                           kind == "card_reward" and not state.get("from_event")):
                    run["result"] = dict(won=state.get("victory", True), floor=ctx["floor"],
                                         **fields(state["player"], "hp", "max_hp"))
                    if cohort:
                        run["result"].update(fields(ctx, "act", "bosses_beaten"))
                    run["end"] = compact(state)
                    break
                if state.get("round", 0) > 150 or len(run["steps"]) >= (3000 if cohort else 2000):
                    raise TimeoutError(f"Stalled on floor {ctx['floor']} at {kind}")
                step = dict(state=compact(state))
                run["steps"].append(step)
                if kind == "map_select" or act != ctx["act"]:
                    act = ctx["act"]
                    step["map"] = send(dict(cmd="get_map"))
                # The server folds removal and smithing into the parent menu.
                if kind == "card_select" and len(run["steps"]) > 1 and state.get("cancelable"):
                    prior = run["steps"][-2]
                    if prior["move"].get("action") == "remove_card" or prior["state"]["decision"] == "rest_site":
                        state = dict(state, cancelable=False)
                step["move"] = random_move(state, rng)
                state = send(step["move"])
                # A failed action can leave IsPlayPhase true even after the CLI's
                # five-second wait. Repeating End Turn would return the same frame forever.
                # Ambergris grants another turn in the same round. Require
                # the entire screen to be unchanged, apart from diagnostics.
                if step["move"].get("action") == "end_turn" and state.get("decision") == "combat_play":
                    previous = step["state"]
                    if compact(state) | {"exception": None} == previous | {"exception": None}:
                        raise TimeoutError(f"End turn stalled on floor {ctx['floor']}: "
                                           f"{state.get('exception') or previous.get('exception', '')}")
    except Exception as error:
        run["error"] = f"{type(error).__name__}: {error}"
        run["result"] = None
    return run


def save(path, data):
    temp = path.with_suffix(".tmp")
    text = json.dumps(data, separators=(",", ":")) + "\n"
    if path.suffix == ".gz":
        temp.write_bytes(gzip.compress(text.encode(), compresslevel=3))
    else:
        temp.write_text(text)
    temp.replace(path)


def load(path):
    if path.suffix == ".gz":
        with gzip.open(path) as f:
            return json.load(f)
    return json.loads(path.read_text())


def recordings():
    return sorted(FOLDER.glob("[0-9]*.json"))


def record_runs(count, cohort=None):
    folder = ACTS / cohort if cohort else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    paths = sorted(folder.glob("[0-9]*.json.gz")) if cohort else recordings()

    def finished_run(run):
        return bool(run["result"]) and (not cohort or run["result"]["act"] > 1)

    finished = sum(finished_run(load(p)) for p in paths)
    if finished >= count:
        print(f"{finished} finished recordings already saved")
        return
    build_observer()
    started = time.monotonic()
    consecutive = 0
    number = -1 if cohort else 1000
    while finished < count:
        number += 1
        path = folder / (f"{number:04}.json.gz" if cohort else f"{number:04}.json")
        if path.exists():
            continue
        run = record(number, cohort) if cohort else record(number)
        save(path, run)
        if finished_run(run):
            finished += 1
            consecutive = 0
        else:
            consecutive += 1
        print(f"{finished}/{count} {run['seed']} steps={len(run['steps'])} "
              f"{run['result'] or run['error'].splitlines()[0][:150]} elapsed={time.monotonic()-started:.1f}s", flush=True)
        if consecutive >= 5 and (not cohort or not run["steps"]):
            raise SystemExit("Five consecutive errors. Check the recordings before resuming.")


def coord(node):
    return node["row"], node["col"]


def room_type(node):
    return {"Unknown": "?", "RestSite": "rest_site"}.get(node["type"], node["type"].lower())


def free_travel(player):
    return any(r["id"] == "WINGED_BOOTS" and r["counter"] > 0 for r in player["relics"])


class Map:
    """For each child, count rooms strictly after it, including the boss."""

    def __init__(self, data, types):
        self.nodes = {coord(n): n for row in data["rows"] for n in row}
        self.nodes[coord(data["boss"])] = data["boss"]
        self.ahead = {}
        for point in sorted(self.nodes, reverse=True):
            children = [coord(c) for c in self.nodes[point].get("children", [])]
            counts = []
            for i, kind in enumerate(types):
                low = [self.ahead[c][i][0] + (room_type(self.nodes[c]) == kind) for c in children]
                high = [self.ahead[c][i][1] + (room_type(self.nodes[c]) == kind) for c in children]
                counts.append((min(low, default=0), max(high, default=0)))
            self.ahead[point] = tuple(counts)

    def rooms(self, pos, player):
        # Winged Boots opens the whole next row while a charge remains.
        if free_travel(player) or pos[0] == 0:
            points = [p for p in self.nodes if p[0] == pos[0] + 1]
        else:
            points = [coord(c) for c in self.nodes[pos].get("children", [])]
        return {pt: (room_type(self.nodes[pt]), self.ahead[pt]) for pt in points}


def option_key(key):
    # Catalog.Runs.OptionKey uses the event's local key (Neow uses the class name).
    value = 2166136261
    for ch in key:
        value = ((value ^ ord(ch)) * 16777619) & 0xffffffff
    return value % 1023 + 1


def option(kind, key=0, relic=None, potion=None, price=0, enabled=True, amounts=(0, 0, 0)):
    return kind, key, relic, potion, price, amounts, enabled


def event_amounts(state, item, price):
    # vars contains values for *every* option and sometimes future relic
    # triggers. Read only immediate amounts in this button's description.
    text = item["description"] or ""
    values = item["vars"] or {}
    changes = Counter()
    for verb, key, literal, unit in re.findall(
            r"(gain|obtain|lose|take|heal) (?:\{(\w+)\}|(\d+)) (max hp|hp|damage|gold)", text, re.I):
        amount = values[key] if key else int(literal)
        changes[unit.lower()] += -amount if verb.lower() in ("lose", "take") else amount
    if "Upon pickup, raise your Max HP by {MaxHp}" in text:
        changes["max hp"] = values["MaxHp"]
    if "lose all Gold" in text:
        changes["gold"] = -state["player"]["gold"]
    return (0 if price else changes["gold"]), changes["hp"] + changes["damage"], changes["max hp"]


def button(event, item):
    parts = item["text_key"].split(".")
    key = parts[-1]
    if event == "DOLL_ROOM" and key == "title":
        return parts[0]  # The second page uses the relic's own title key.
    if event == "TRIAL" and key in ("GUILTY", "INNOCENT"):
        return parts[2] + "_" + key
    if event == "COLOSSAL_FLOWER":
        return re.sub("_[12]$", "", key)
    if event == "ZEN_WEAVER" and key == "LOCKED":
        # GenerateInitialOptions keeps each disabled button in its own place.
        return ("BREATHING_TECHNIQUES", "EMOTIONAL_AWARENESS", "ARACHNID_ACUPUNCTURE")[item["index"]]
    if event in ("WATERLOGGED_SCRIPTORIUM", "GRAVE_OF_THE_FORGOTTEN"):
        return key.removesuffix("_LOCKED")
    return key


def event_option(state, item):
    event = state["event"]
    key = button(event, item)
    variables = item["vars"] or {}
    relic, potion, price = item["relic"], None, 0
    if item.get("relic_class"):
        key = item["relic_class"]
    elif event == "NEOW":
        key = key.title().replace("_", "")
    if event == "THE_FUTURE_OF_POTIONS":
        potion = item["potion"]
        key = "POTION_" + item["card_type"].title()
    if event == "TABLET_OF_TRUTH" and key == "DECIPHER_1":
        key = "DECIPHER"  # Initial page uses a different localization key.
    if (event, key) == ("MORPHIC_GROVE", "GROUP"):
        price = state["player"]["gold"]
    cost = re.search(r"(?:Pay|Requires|Lose) \{(\w+)\} Gold", item["description"] or "")
    if cost:
        price = variables[cost[1]]
    if (event, key) == ("RANWID_THE_ELDER", "GOLD"):
        price = variables["Gold"]  # The price is in the title.
    if event == "DOLL_ROOM" and item["text_key"].endswith(".title"):
        relic = key
    # The CLI's numeric projection of a content variable (e.g. {Relic})
    # is 0. The fixed items are identified by their event and option.
    if (event, key) in {("DROWNING_BEACON", "BOTTLE"), ("POTION_COURIER", "GRAB_POTIONS")}:
        potion = "GLOWWATER_POTION" if event == "DROWNING_BEACON" else "FOUL_POTION"
    relic = {
        ("SUNKEN_STATUE", "GRAB_SWORD"): "SWORD_OF_STONE",
        ("ROOM_FULL_OF_CHEESE", "SEARCH"): "CHOSEN_CHEESE",
        ("DROWNING_BEACON", "CLIMB"): "FRESNEL_LENS",
        ("GRAVE_OF_THE_FORGOTTEN", "ACCEPT"): "FORGOTTEN_SOUL",
        ("LOST_WISP", "CLAIM"): "LOST_WISP",
        ("ROUND_TEA_PARTY", "ENJOY_TEA"): "ROYAL_POISON",
        ("WAR_HISTORIAN_REPY", "UNLOCK_CAGE"): "HISTORY_COURSE",
    }.get((event, key), relic)
    if event in ("TEA_MASTER", "HUNGRY_FOR_MUSHROOMS") or key == "POLLINOUS_CORE":
        relic = key
    return option("event_option", option_key(key), relic, potion, price, not item["is_locked"],
                  event_amounts(state, item, price))


def asked(steps, i):
    """Name the source of the selection, including gifts from Neow's Bones."""
    state = steps[i]["state"]
    if "hand" in state:
        return 0, None
    event = state.get("event")
    key = 0
    if event:
        for j in range(i-1, -1, -1):
            prev = steps[j]["state"]
            if prev.get("event") != event:
                break
            if prev["decision"] == "event_choice":
                index = steps[j]["move"]["args"]["option_index"]
                key = event_option(prev, prev["options"][index])[1]
                break
    before = steps[i-1]["state"]["player"]["relics"]
    after = state["player"]["relics"]
    # LordsParasol.PurchaseEverything ends with its own removal, after all
    # other purchases. The last acquired shop relic may just be Bread.
    if (state.get("room") == "Shop" and steps[i-1]["state"]["decision"] != "shop"
            and i+1 < len(steps) and steps[i+1]["state"]["decision"] == "shop"
            and any(r["id"] == "LORDS_PARASOL" for r in before)):
        return key, "LORDS_PARASOL"
    return key, after[-1]["id"] if len(after) > len(before) else None


# Named cards in button text, including fixed substitutions for the CLI's
# numeric placeholders ({Curse}, {BirdCard}, etc.). Random rewards have no ID.
EVENT_CARDS = {
    ("NEOW", "CURSED_PEARL"): ("GREED",),
    ("NEOW", "DOWSING_ROD"): ("DOWSING",),
    ("NEOW", "HEFTY_TABLET"): ("INJURY",),
    ("NEOW", "NEOWS_SACRIFICE"): ("GUILTY",),
    ("NEOW", "NEOWS_TORMENT"): ("NEOWS_FURY",),
    ("NEOW", "LARGE_CAPSULE"): ("STRIKE_IRONCLAD", "DEFEND_IRONCLAD"),
    ("NEOW", "LEAFY_POULTICE"): ("STRIKE_IRONCLAD", "DEFEND_IRONCLAD"),
    ("AMALGAMATOR", "COMBINE_STRIKES"): ("ULTIMATE_STRIKE",),
    ("AMALGAMATOR", "COMBINE_DEFENDS"): ("ULTIMATE_DEFEND",),
    ("BUGSLAYER", "EXTERMINATION"): ("EXTERMINATE",),
    ("BUGSLAYER", "SQUASH"): ("SQUASH",),
    ("CRYSTAL_SPHERE", "PAYMENT_PLAN"): ("DEBT",),
    ("FIELD_OF_MAN_SIZED_HOLES", "RESIST"): ("NORMALITY",),
    ("GRAVE_OF_THE_FORGOTTEN", "CONFRONT"): ("DECAY",),
    ("LOST_WISP", "CLAIM"): ("DECAY",),
    ("REFLECTIONS", "SHATTER"): ("BAD_LUCK",),
    ("SPIRIT_GRAFTER", "LET_IT_IN"): ("METAMORPHOSIS",),
    ("THE_LANTERN_KEY", "KEEP_THE_KEY"): ("LANTERN_KEY",),
    ("TRIAL", "MERCHANT_GUILTY"): ("REGRET",),
    ("TRIAL", "MERCHANT_INNOCENT"): ("SHAME",),
    ("TRIAL", "NOBLE_INNOCENT"): ("REGRET",),
    ("TRIAL", "NONDESCRIPT_INNOCENT"): ("DOUBT",),
    ("TRIAL", "NONDESCRIPT_GUILTY"): ("DOUBT",),
    ("ZEN_WEAVER", "BREATHING_TECHNIQUES"): ("ENLIGHTENMENT",),
    ("BYRDONIS_NEST", "TAKE"): ("BYRDONIS_EGG",),
    ("ENDLESS_CONVEYOR", "SEAPUNK_SALAD"): ("FEEDING_FRENZY",),
    ("LUMINOUS_CHOIR", "REACH_INTO_THE_FLESH"): ("SPORE_MIND",),
    ("PUNCH_OFF", "NAB"): ("INJURY",),
    ("SUNKEN_TREASURY", "SECOND_CHEST"): ("GREED",),
    ("THE_LEGENDS_WERE_TRUE", "NAB_THE_MAP"): ("SPOILS_MAP",),
    ("THIS_OR_THAT", "ORNATE"): ("CLUMSY",),
    ("UNREST_SITE", "REST"): ("POOR_SLEEP",),
    ("WELLSPRING", "BATHE"): ("GUILTY",),
    ("WOOD_CARVINGS", "BIRD"): ("PECK",),
    ("WOOD_CARVINGS", "TORUS"): ("TORIC_TOUGHNESS",),
}


def check_event_cards(steps, i, data, cards):
    state = steps[i]["state"]
    linked = [(data["option_keys"][b-1] if b else 0, card)
              for b, card in zip(data["bundle"], cards)]
    if state["event"] == "SLIPPERY_BRIDGE":
        # The CLI interprets RandomCard.BaseValue (0) as a deck index. Old
        # recordings lack the actual index, so use the deck change on accept.
        deck = state["player"]["deck"]
        candidates = Counter(real_card(c) for c in deck if c["removable"])
        index = state["options"][0].get("deck_index")
        if index is not None:
            if not 0 <= index < len(deck):
                return "bridge index", index, list(candidates)
            candidates = Counter([real_card(deck[index])])
        elif steps[i]["move"]["args"]["option_index"] == 0 and i+1 < len(steps):
            candidates -= Counter(real_card(c) for c in steps[i+1]["state"]["player"]["deck"])
        if len(linked) != 1 or linked[0][0] != option_key("OVERCOME") or linked[0][1] not in candidates:
            return "bridge card", list(candidates), linked
    else:
        expected = [(event_option(state, o)[1], "CARD." + card, False, "")
                    for o in state["options"] if not o["is_locked"]
                    for card in EVENT_CARDS.get((state["event"], button(state["event"], o)), ())]
        actual = [(key, c[0], c[1], c[5]) for key, c in linked]
        if Counter(expected) != Counter(actual):
            return "event cards", expected, actual


def real_card(card, live=False, pile=False):
    # A played X-cost card can still show its last X in GetResolved (check_decks).
    from check_decks import EFFECTS, X_COST
    # Kaleidoscope can also supply X-cost cards from the other characters.
    x_cost = X_COST + ("CARD.TEMPEST", "CARD.SKEWER", "CARD.MALAISE", "CARD.MULTI_CAST",
                       "CARD.ERADICATE", "CARD.DIRGE", "CARD.VOLLEY", "CARD.HEAVENLY_DRILL")
    cost = 0 if card["id"] in x_cost else card.get("card_cost", card["cost"])
    effects = tuple(sorted((k, v) for k, v in (card["stats"] or {}).items() if k in EFFECTS and v))
    # In-combat selection lists use BaseValue, whereas the server has live previews.
    return (card["id"], card["upgraded"], cost, card["type"], card["target_type"],
            "" if pile else enchantment(card), None if live else effects)


def sim_cards(arrays, labels, enchants=None):
    ids, types, targets, numbers, keys, amounts = (x[0].tolist() for x in arrays)
    cards = []
    for i, card in enumerate(ids):
        if card:
            effects = tuple(sorted((labels["effect"][k], int(v)) for k, v in zip(keys[i], amounts[i]) if k and v))
            enchant = labels["enchantment"][enchants[i]].split(".")[1] if enchants and enchants[i] else ""
            cards.append((labels["card"][card], bool(numbers[i][1]), int(numbers[i][0]),
                          labels["type"][types[i]], labels["target"][targets[i]], enchant, effects))
    return cards


def occurrence(items, i):
    # Position breaks ties only between indistinguishable copies.
    return items[i], items[:i].count(items[i])


def deck_options(cards, price, action="card"):
    # Magnitudes can still differ for copies with the same enchantment ID.
    offers = {}
    seen = Counter()
    for card in cards:
        key = face(card)
        if key not in offers:
            item = action, real_card(card), price
            n = seen[item]
            offers[key] = item if not n else (*item, n)
            seen[item] += 1
    return offers


def fight_action(state, move, cards):
    if move["action"] == "end_turn":
        return SKIP
    args = move["args"]
    target = None
    if "target_index" in args:
        target = occurrence([e["id"] for e in state["enemies"]], args["target_index"])
    if move["action"] == "use_potion":
        potion = state["player"]["potions"][args["potion_index"]]
        return "potion", potion["id"], potion["slot"], target
    card, copy = occurrence(cards, args["card_index"])
    return "play", card, copy, target


SKIP = ("skip",)


def pick_options(state, remaining, count):
    # Separate slots in hand. For identical off-hand cards, Run takes
    # the first unpicked copy in the original candidate order.
    live = "hand" in state
    choices = {}
    if not live:
        options = deck_options(remaining.values(), 0)
    for i, c in remaining.items():
        if live:
            key = "card", real_card(c, True), 0
            if c["hand_index"] >= 0:
                key = *key, c["hand_index"]
        else:
            key = options[face(c)]
        choices.setdefault(key, i)
    if count >= state["min_select"] or count == 0 and state.get("cancelable"):
        choices[SKIP] = None
    return choices


def picks(state, move):
    """Expand a CLI subset into the server's successive decisions."""
    cards = state["cards"]
    low, high = state["min_select"], min(state["max_select"], len(cards))
    if low == len(cards) and not state.get("cancelable"):
        return
    remaining = dict(enumerate(cards))
    selected = move["args"].get("indices", "")
    indices = list(map(int, selected.split(","))) if selected else []
    if len(indices) < high:
        indices.append(None)
    for n, index in enumerate(indices):
        options = pick_options(state, remaining, n)
        if index is None:
            choice = SKIP
        else:
            # A historical recording may pick a different Goopy amount
            # behind one off-hand slot. Report the unavailable move as a diff.
            card = remaining[index]
            choice = next((k for k, j in options.items() if j is not None and
                           (j == index or (card["hand_index"] < 0 and face(remaining[j]) == face(card)
                                           and remaining[j]["cost"] == card["cost"]))),
                          ("unoffered pick", face(card)))
            remaining.pop(index)
        if "hand" in state or len(options) > 1:
            yield "card_pick", list(options), choice, (low, high)


def menu(step, following, rooms):
    """Return the legal actions in terms of the things they point to."""
    state, move = step["state"], step["move"]
    kind = state["decision"]
    if kind == "treasure":
        items = [option("relic", relic=r) for r in state["relics"]] + [SKIP]
        return "treasure", items, items[move["index"]]
    args, name = move.get("args", {}), move.get("action")
    if kind == "combat_play":
        # The full hand, including effect previews, is checked separately.
        cards = [real_card(c)[:-1] for c in state["hand"]]
        return "fight", [fight_action(state, m, cards) for m in fight_moves(state)], fight_action(state, move, cards)
    if kind == "map_select":
        items = list(rooms.values())
        choices = [occurrence(items, i) for i in range(len(items))]
        return "map", choices, choices[list(rooms).index(coord(args))]
    if kind == "event_choice":
        items = [event_option(state, o) for o in state["options"]]
        return "event", items, items[args["option_index"]]
    if kind == "bundle_select":
        items = [("bundle", tuple(real_card(c) for c in b["cards"])) for b in state["bundles"]]
        return "card_pick", items, items[args["bundle_index"]]
    if kind == "card_reward":
        items = [("card", real_card(c), 0) for c in state["cards"]]
        alternatives = {k: option("reward_alternative", option_key(k)) for k in state.get("alternatives", [])}
        if move.get("cmd") == "alternative":
            chosen = alternatives[move["key"]]
        else:
            chosen = SKIP if name == "skip_card_reward" else items[args["card_index"]]
        offered = list(dict.fromkeys(items)) + ([SKIP] if state["can_skip"] else [])
        return "card_reward", offered + list(alternatives.values()), chosen
    player = state["player"]
    if kind == "shop":
        items, selected = [], None
        for m in stock(state):
            what = m["action"]
            if what == "remove_card":
                price = state["card_removal_cost"]
                break
            if what == "leave_room":
                item = SKIP
            else:
                product = what.removeprefix("buy_")
                raw = state[product + "s"][m["args"][product + "_index"]]
                if product == "card":
                    item = "buy_card", real_card(raw), raw["cost"]
                else:
                    item = option(product, price=raw["cost"], **{product: raw["id"]})
            if move == m:
                selected = item
            if item not in items:
                items.append(item)
        else:
            return "shop", items, selected
        selecting, flag, label = name == "remove_card", "removable", "shop"
    elif kind == "rest_site":
        opts = state["options"]
        items = [option(o["option_id"].lower()) for o in opts if o["is_enabled"] and o["option_id"] != "SMITH"]
        key = opts[args["option_index"]]["option_id"]
        selected = option(key.lower())
        if not any(o["option_id"] == "SMITH" and o["is_enabled"] for o in opts):
            return "rest", items, selected
        selecting, price, flag, label = key == "SMITH", 0, "upgradable", "rest"
    else:
        raise ValueError(f"Unknown screen {kind}")
    # SMITH and remove_card open another CLI screen. The server folds the
    # eligible deck cards into the parent menu even when we choose to leave.
    cards = [c for c in player["deck"] if c[flag]]
    if selecting:
        if following["state"]["decision"] == "card_select":
            cards = following["state"]["cards"]
            picked = int(following["move"]["args"]["indices"])
        elif len(cards) == 1:
            picked = 0
        else:
            raise ValueError(f"Expected a card selection after {kind}")
    options = deck_options(cards, price, "remove_card" if kind == "shop" else "card")
    if selecting:
        selected = options[face(cards[picked])]
    return label, items + list(options.values()), selected


class MapMismatch(ValueError):
    """The CLI prompt and its map query disagree in this recording."""

    def __init__(self, step, field, prompt, graph):
        super().__init__(field, prompt, graph)
        self.step = step


def decisions(run, types):
    graph = Map(run["map"], types)
    pos = coord(run["map"]["current_coord"])
    steps = run["steps"]
    skip = False
    act = 1
    for i, step in enumerate(steps):
        if "move" not in step and run.get("error"):
            break
        if skip:
            skip = False
            continue
        state = step["state"]
        kind, player = state["decision"], state["player"]
        if state.get("context", {}).get("act", 1) != act:
            act = state["context"]["act"]
            graph = Map(step["map"], types)
            pos = coord(step["map"]["current_coord"])
        if kind == "map_select":
            graph = Map(step["map"], types)
            current = coord(step["map"]["current_coord"])
            if current != pos:
                raise MapMismatch(i, "get_map position", pos, current)
        rooms = graph.rooms(pos, player)
        if kind == "map_select":
            choices = sorted((coord(n), room_type(n)) for n in state["choices"])
            expected = sorted((pt, room[0]) for pt, room in rooms.items())
            if choices != expected:
                raise MapMismatch(i, "get_map rooms", choices, expected)
            if state["room"] == "Treasure" and steps[i-1]["state"]["decision"] != "treasure":
                # TreasureState takes the first relic before returning to the map.
                # Silver Crucible can suppress both gold and the entire offer.
                before = steps[i-1]["state"]["player"]["relics"]
                new = Counter(r["id"] for r in player["relics"]) - Counter(r["id"] for r in before)
                if new:
                    take = option("relic", relic=next(iter(new)))
                    yield i, rooms, "treasure", [SKIP, take], take, None
            pos = coord(step["move"]["args"])
        if kind == "card_select":
            for pick in picks(state, step["move"]):
                yield i, rooms, *pick
            continue
        following = steps[i+1] if i+1 < len(steps) else None
        if not following and not run["result"] and kind in ("shop", "rest_site"):
            break  # A failed removal or smith may have no choice of card to replay.
        label, items, selected = menu(step, following, rooms)
        if kind in ("rest_site", "shop") and selected and selected[0] in ("card", "remove_card"):
            skip = following["state"]["decision"] == "card_select"
        count = sum(it[-1] for it in items) if label == "event" else len(items)
        if label == "fight" or count > 1:
            yield i, rooms, label, items, selected, None


def sim_rooms(data, labels):
    return [(labels["room_type"][t], tuple(map(tuple, ahead))) for t, ahead
            in zip(data["room_types"], data["room_ahead"]) if t]


def sim_menu(obs, labels, data, rooms, cards, state):
    """Decode the move mask independently of the recorded order."""
    live = "hand" in state
    c, t, mask = (x[0].tolist() for x in obs.moves)
    positions = [(i, p, q) for i, (p, q, enabled) in enumerate(zip(c, t, mask)) if enabled]
    first_enemy = len(data["card_prices"]) + 1
    enemies = [labels["enemy"][e] for e in obs.enemies["enemy_ids"][0].tolist() if e]
    first_potion = first_enemy + obs.enemies["enemy_ids"].shape[1] + 3
    first_room = first_potion + len(data["potion_ids"])
    first_option = first_room + len(data["room_types"])

    def model(name, index):
        return labels[name][index].split(".")[1] if index else None

    items = {}
    for j, code in enumerate(data["option_kinds"]):
        if not code:
            continue
        kind = labels["option_kind"][code]
        pos = first_option + j
        if kind == "card_bundle":
            items[pos] = "bundle", tuple(c for c, b in zip(cards, data["bundle"]) if b == j+1)
        else:
            items[pos] = option(kind, data["option_keys"][j],
                                model("relic", data["option_relics"][j]),
                                model("potion", data["option_potions"][j]),
                                data["option_prices"][j], any(p == pos for _, p, _ in positions),
                                (data["option_gold"][j], data["option_hp"][j], data["option_max_hp"][j]))
    choice = labels["choice"][data["choice"]]
    fight = choice == "fight"
    if fight:
        cards = [card[:-1] for card in cards]
    offered = []
    moves = {}
    seen = Counter()
    for i, pos, target in positions:
        aim = occurrence(enemies, target - first_enemy) if target else None
        if pos == 0:
            item = SKIP
        elif pos >= first_option:
            item = items[pos]
        elif pos >= first_room:
            item = occurrence(rooms, pos - first_room)
        elif pos >= first_potion:
            slot = pos - first_potion
            item = "potion", model("potion", data["potion_ids"][slot]), slot, aim
        elif fight:
            item = "play", *occurrence(cards, pos - 1), aim
        else:
            card = cards[pos - 1]
            if live:
                card = (*card[:-1], None)
            zone = int(obs.zone[0, pos - 1])
            action = "card"
            if choice == "shop":
                action = {2: "buy_card", 3: "remove_card"}.get(zone, f"invalid zone {zone}")
            item = action, card, data["card_prices"][pos - 1]
            if live and zone == 1:
                item = *item, pos - 1
            if not live:
                seen[item] += 1
                if seen[item] > 1:
                    item = *item, seen[item] - 1
        if not (live and not fight and item in moves):
            offered.append(item)
        moves.setdefault(item, i)
    offered.extend(item for pos, item in items.items() if not any(p == pos for _, p, _ in positions))
    return offered, moves


def common(state, obs, labels, names, data, cards):
    from check_sim import state as combat_state
    import numpy as np

    p = state["player"]
    stats = obs.player[0][0].tolist()
    potions = [None] * p["potion_slots"]
    for item in p["potions"]:
        potions[item["slot"]] = item["id"]
    real = dict(**fields(p, "hp", "max_hp", "block", "gold", "relics"),
                potions=potions, event=state.get("event"), ascension=0, act=state["context"]["act"])
    actual = dict(hp=round(stats[0]*100), max_hp=round(stats[1]*100), block=round(stats[2]*100),
                  gold=round(math.expm1(stats[7]*math.log(101))),
                  ascension=round(stats[9]*10), act=round(stats[10]*3),
                  relics=[dict(id=labels["relic"][k].split(".")[1], counter=n)
                          for k, n in zip(data["relic_ids"], data["relic_counters"]) if k],
                  potions=[labels["potion"][k].split(".")[1] if k else None
                           for k in data["potion_ids"][:data["potion_slots"]]],
                  event=labels["event"][data["event"]].split(".")[1] if data["event"] else None)
    if "power_ids" in p:
        real["power_ids"] = sorted(p["power_ids"])
        actual["power_ids"] = sorted(labels["power"][k].split(".")[1]
                                     for k in obs.player[1][0, 0].tolist() if k)
    if "hand" in state:
        saved = real_state(state)
        shown = combat_state(obs, labels, names)
        # Only zone 1 is the hand during a pick. The rest are candidates from
        # another pile, with no promise of a common order.
        n = obs.zone[0].tolist().count(1)
        shown["hand"] = shown["hand"][:n]
        for c, raw in zip(saved["hand"], state["hand"]):
            _, _, c["cost"], c["type"], _, c["enchantment"], c["effects"] = real_card(raw)
        for c, card in zip(shown["hand"], cards):
            c["type"], c["enchantment"], c["effects"] = card[3], card[5], card[6]
        # As in check_decks, the server sends enemy HP in single precision.
        for e in saved["enemies"]:
            for key in ("hp", "max_hp"):
                e[key] = int(np.float32(e[key]))
        real.update(saved, exhaust_pile_count=state["exhaust_pile_count"])
        actual.update(shown, exhaust_pile_count=int(obs.copies[0, 2].sum()))
    else:
        deck = sim_cards(obs.piles, labels)
        real["deck"] = sorted(real_card(c, pile=True) for c in p["deck"])
        actual["deck"] = sorted(c for c, n in zip(deck, obs.copies[0, 0].tolist()) for _ in range(int(n)))
    return real, actual


def detail(state):
    return state.get("event") or state.get("encounter") or state.get("room")


def reason(field, state):
    if match := re.match(r"relics\[(\d+)\].counter", field):
        return state["player"]["relics"][int(match[1])]["id"] + " counter"
    if field.startswith("hand[") and field.endswith(".effects"):
        return state["hand"][int(re.search(r"\d+", field)[0])]["id"] + " preview"
    return str(detail(state)) + " " + re.sub(r"\[\d+\]", "[]", field)


def screen(obs, labels):
    data = {k: v[0].tolist() for k, v in obs.run.items()}
    kind = labels["choice"][data["choice"]]
    floor = round(obs.player[0][0, 11].item() * 50)
    return data, kind, floor


class Difference(Exception):
    """The first field, real value and simulator value that disagree."""


def check_prompt(obs, labels, names, encounters, steps, i, rooms, kind, menu_items, limits):
    state = steps[i]["state"]
    ctx = state["context"]
    data, shown, floor = screen(obs, labels)
    boss = encounters[data["boss"]-1] if data["boss"] else None
    # The two act variants have disjoint boss pools.
    act = "Overgrowth" if boss in ("CEREMONIAL_BEAST_BOSS", "THE_KIN_BOSS", "VANTOM_BOSS") else "Underdocks"
    act = {1: act, 2: "Hive", 3: "Glory"}.get(data["act"])
    for key, a, b in (("choice", kind, shown), ("floor", ctx["floor"], floor),
                      ("act", ctx["act_name"], act), ("boss", ctx["boss"]["id"], boss)):
        if a != b:
            raise Difference((key, a, b))
    visible = sim_rooms(data, labels)
    if sorted(rooms.values()) != sorted(visible):
        raise Difference(("room_ahead", sorted(rooms.values()), sorted(visible)))
    cards = sim_cards(obs.cards, labels, data["card_enchants"])
    if any(data["card_enchants"][len(cards):]):
        raise Difference(("card_enchants padding", 0, data["card_enchants"][len(cards):]))
    if kind == "card_pick" and state["decision"] == "card_select":
        # Multi-picks leave picked, disabled cards on screen. Check
        # those enchantments too, independently of the legal moves.
        saved = {real_card(c, live=True)[:-1] for c in state["cards"] if c["hand_index"] < 0}
        grid = {c[:-1] for c, z in zip(cards, obs.zone[0].tolist()) if z == 2}
        if saved != grid:
            raise Difference(("pick cards", sorted(saved - grid), sorted(grid - saved)))
    if kind == "event":
        if diff := check_event_cards(steps, i, data, cards):
            raise Difference(diff)
    for field in ("option_gold", "option_hp", "option_max_hp"):
        if any(value for value, k in zip(data[field], data["option_kinds"]) if kind != "event" or not k):
            raise Difference((field, 0, data[field]))
    key, relic = asked(steps, i) if kind == "card_pick" else (0, None)
    source = labels["relic"][data["asked_relic"]].split(".")[1] if data["asked_relic"] else None
    if (key, relic) != (data["asked_key"], source):
        raise Difference(("asked", (key, relic), (data["asked_key"], source)))
    # CLI treasure is automatic. Its player summary is after the grant,
    # so compare it on the next shared prompt, not against pre-grant HP.
    if kind != "treasure" or state["decision"] == "treasure":
        real, actual = common(state, obs, labels, names, data, cards)
        if diff := first_difference(real, actual):
            raise Difference(diff)
    if limits and tuple(obs.picks[0].tolist()) != limits:
        raise Difference(("picks", limits, obs.picks[0].tolist()))
    offered, moves = sim_menu(obs, labels, data, visible, cards, state)
    expected, received = Counter(menu_items), Counter(offered)
    if expected != received:
        missing = list((expected - received).elements())
        extra = list((received - expected).elements())
        raise Difference(("options", missing, extra))
    return moves


def replay(sim, obs, run, labels, names, counts):
    """Compare successive shared prompts. Never substitute an action after a difference."""
    steps = run["steps"]
    result = None
    number = 0

    def stop(diff, cause=None):
        field, a, b = diff
        state = steps[i]["state"]
        problem = dict(seed=run["seed"], floor=state["context"]["floor"], step=i+1,
                       choice=number, screen=state["decision"], room=detail(state),
                       cause=cause or reason(field, state), field=field, real=a, sim=b)
        return (obs if result and result.ended else None), problem

    prompts = iter(decisions(run, labels["room_type"][1:]))
    while True:
        try:
            i, rooms, kind, menu_items, selected, limits = next(prompts)
        except StopIteration:
            break
        except MapMismatch as error:
            i = error.step
            number += 1
            return stop(error.args, "CLI map inconsistency")
        state = steps[i]["state"]
        number += 1
        if result and result.ended:
            return stop(("early end", kind, result.error or result.outcome))
        counts[kind] += 1
        if "bosses_beaten" in state["context"]:
            beaten = result.bosses_beaten if result else 0
            if beaten != state["context"]["bosses_beaten"]:
                return stop(("bosses_beaten", state["context"]["bosses_beaten"], beaten))
        try:
            moves = check_prompt(obs, labels, names, sim.encounters, steps, i, rooms, kind, menu_items, limits)
        except Difference as error:
            return stop(error.args[0])
        if selected not in moves:
            return stop(("move", selected, list(moves)))
        obs, (result,) = sim.step([moves[selected]])
        if result.seed != run["seed"] or result.error:
            return stop(("server", run["seed"], result.error or result.seed))
    number += 1
    i = len(run["steps"]) - 1
    if not run["result"]:
        # A diagnostic prefix can never be scored as a completed run.
        return (obs if result and result.ended else None), None
    if not result or result.outcome not in (1, 2):
        return stop(("outcome", run["result"], result))
    final = dict(won=result.outcome == 1, floor=result.floor, hp=result.hp, max_hp=result.max_hp)
    if "act" in run["result"]:
        final.update(act=result.act, bosses_beaten=result.bosses_beaten)
    if diff := first_difference(run["result"], final, "result"):
        return stop(diff)
    counts["results"] += 1
    return obs, None


def coverage(run, totals):
    seen = defaultdict(set)
    for step in run["steps"] + [dict(state=run["end"])]:
        s = step["state"]
        floor = s["context"]["floor"]
        if s["room"]:
            seen["rooms"].add((floor, s["room"]))
        if s.get("event"):
            seen["events"].add((floor, s["event"]))
        if s.get("encounter"):
            seen["encounters"].add((floor, s["encounter"]))
        if s["decision"] == "map_select":
            destination = coord(step["move"]["args"])
            for node in s["choices"]:
                if coord(node) == destination:
                    totals["travel"][room_type(node)] += 1
                    break
        for key in ("relics", "potions"):
            seen[key].update((0, item["id"]) for item in s["player"][key])
        if step.get("move", {}).get("action") == "use_potion":
            item = s["player"]["potions"][step["move"]["args"]["potion_index"]]
            totals["used"][item["id"]] += 1
    for name, values in seen.items():
        totals[name].update(k for _, k in values)
    for name in {s["state"]["context"]["act_name"] for s in run["steps"]}:
        totals["acts"][name] += 1
    totals["outcomes"][("high" if run["hp"] else "normal") +
                       ("_won" if run["result"]["won"] else "_lost")] += 1
    if (end := run["end"]).get("encounter") and end["room"] == "Boss":
        totals["bosses"][end["encounter"]] += 1


def groups(problems):
    result = defaultdict(list)
    for p in problems:
        result[p["cause"]].append(p)
    return result


def compare(files, output, acts=1):
    names = power_names()
    paths, errors, queue = [], [], []
    totals = defaultdict(Counter)
    for path in files:
        run = load(path)
        if not run["result"] or run.get("error"):
            last = run["steps"][-1]["state"] if run["steps"] else {}
            errors.append(dict(seed=run["seed"], cause=detail(last) or "startup",
                               error=run.get("error", "incomplete")))
            if acts == 1 or not last:
                continue
        else:
            coverage(run, totals)
        paths.append(path)
        queue.append((run["seed"], run["hp"]))
    problems, partial = [], []
    if not queue:
        print(f"runs={len(errors)} errors={len(errors)} finished=0 matched=0/{len(errors) if acts > 1 else 0} choices=0")
        for kind, examples in groups(errors).items():
            print("error", kind, len(examples), examples[0]["seed"], examples[0]["error"][:140])
        return
    from sts2rl.sim import RunSim
    with RunSim(queue, slots=1, acts=acts) as sim:
        labels = {k: list(v) for k, v in (sim.card_vocab | sim.enemy_vocab | sim.run_vocab).items()}
        for power in labels["power"][2:]:
            entry = power.split(".")[1]
            names.setdefault(entry, entry + ".title")
        totals["choices"].update(dict.fromkeys(labels["choice"][1:], 0))
        obs = None
        for path in paths:
            run = load(path)
            if obs is None:
                obs = sim.reset()
            obs, diff = replay(sim, obs, run, labels, names, totals["choices"])
            if diff:
                (problems if run["result"] else partial).append(diff)
    n = len(files) - len(errors)
    results = totals["choices"].pop("results", 0)
    denominator = len(files) if acts > 1 else n
    score = f"{100*(n-len(problems))/denominator:.1f}%" if denominator else "n/a"
    print(f"runs={n+len(errors)} errors={len(errors)} finished={n} matched={n-len(problems)}/{denominator} "
          f"({score}) choices={sum(totals['choices'].values())} results={results}")
    for name in ("outcomes", "acts", "rooms", "travel", "bosses", "choices", "encounters",
                 "events", "relics", "potions", "used"):
        print(name, " ".join(f"{k}={v}" for k, v in sorted(totals[name].items())))
    for kind, examples in groups(errors).items():
        print("error", kind, len(examples), examples[0]["seed"], examples[0]["error"].splitlines()[0][:170])
    for kind, examples in groups(problems).items():
        e = examples[0]
        print("first", kind, len(examples), e["seed"], f"floor={e['floor']} choice={e['choice']}",
              e["field"], "real", str(e["real"])[:130], "sim", str(e["sim"])[:130])
    save(output / "differences.json", problems)
    if acts > 1:
        save(output / "errors.json", errors)
        save(output / "prefixes.json", partial)
        for cause, examples in groups(partial).items():
            print("before error", cause, len(examples), examples[0]["seed"])


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if "--acts" in sys.argv:
        cohort = "fresh" if "--fresh" in sys.argv else "acts"
        args = [a for a in sys.argv[1:] if a != "--fresh"]
        if args == ["compare", "--acts", "3"]:
            folder = ACTS / cohort
            compare(sorted(folder.glob("[0-9]*.json.gz")), folder, acts=3)
        elif args[0] == "record" and args[2:] == ["--acts", "3"]:
            record_runs(int(args[1]), cohort)
        else:
            raise SystemExit(__doc__)
    elif sys.argv[1:] == ["compare"]:
        compare(recordings(), FOLDER)
    elif sys.argv[1:] == ["compare", "old"]:
        old = FOLDER / "old"
        compare(sorted(old.glob("[0-9]*.json")), old)
    elif len(sys.argv) == 3 and sys.argv[1] == "record":
        record_runs(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
