"""Random choices for the decision screens in a solo run."""
from math import comb
import random

from sts2rl.agents.random_agent import legal_combat_moves


def action(name, **args):
    """Wrap a choice in the JSON format that the CLI accepts."""
    return {"cmd": "action", "action": name, "args": args}


def potion_moves(state):
    moves = []
    for potion in state["player"].get("potions") or []:
        if not potion:
            continue
        slot = potion["index"]
        if potion["target_type"] == "AnyEnemy":
            for enemy in state["enemies"]:
                moves.append(action("use_potion", potion_index=slot, target_index=enemy["index"]))
        else:
            moves.append(action("use_potion", potion_index=slot))
    return moves


def shop_moves(state):
    gold = state["player"]["gold"]
    moves = [action("leave_room")]
    for kind in ("card", "relic", "potion"):
        for item in state[kind + "s"]:
            if item["is_stocked"] and item["cost"] <= gold:
                index = {kind + "_index": item["index"]}
                moves.append(action("buy_" + kind, **index))
    cost = state.get("card_removal_cost")
    if cost is not None and cost <= gold:
        moves.append(action("remove_card"))
    return moves


def select_cards(state):
    """Choose a uniform subset without listing every possible combination."""
    indices = [card["index"] for card in state["cards"]]
    minimum = state["min_select"]
    maximum = min(state["max_select"], len(indices))
    if not 0 <= minimum <= maximum:
        raise ValueError(f"Cannot select {minimum} to {maximum} from {len(indices)} cards")

    # With three cards and up to one pick, there are three singles and one skip.
    sizes = range(minimum, maximum + 1)
    weights = [comb(len(indices), size) for size in sizes]
    count = random.choices(sizes, weights=weights)[0]
    if count == 0:
        return action("skip_select")
    picked = sorted(random.sample(indices, count))
    return action("select_cards", indices=",".join(map(str, picked)))


def random_run_move(state):
    """Use the current screen to decide which commands we can send."""
    decision = state["decision"]

    if decision == "combat_play":
        return random.choice(legal_combat_moves(state) + potion_moves(state))

    if decision == "map_select":
        node = random.choice(state["choices"])
        return action("select_map_node", col=node["col"], row=node["row"])

    if decision == "card_reward":
        moves = [action("select_card_reward", card_index=c["index"]) for c in state["cards"]]
        if state["can_skip"]:
            moves.append(action("skip_card_reward"))
        return random.choice(moves)

    if decision in ("event_choice", "rest_site"):
        options = [
            option for option in state["options"]
            if option.get("is_enabled", True) and not option.get("is_locked", False)
        ]
        if not options:
            return action("leave_room")
        return action("choose_option", option_index=random.choice(options)["index"])

    if decision == "shop":
        return random.choice(shop_moves(state))

    if decision == "bundle_select":
        return action("select_bundle", bundle_index=random.choice(state["bundles"])["index"])

    if decision == "card_select":
        return select_cards(state)

    if decision == "unknown":
        # The CLI uses this specific label for a room with no decision screen.
        return action("proceed")

    raise ValueError(f"Unsupported decision {decision!r}")
