"""Play one fight using a policy that takes a state and returns a command."""
import json
import random
import time

from sts2rl.client import open_engine


def name(item):
    value = item["name"]
    return value.get("en", "?") if isinstance(value, dict) else value


def show_move(state, move):
    print(f"\nTurn {state['round']} | HP {state['player']['hp']} | Energy {state['energy']}")
    print("Hand:", ", ".join(f"[{c['index']}] {name(c)}" for c in state["hand"]))
    print("Enemies:", ", ".join(
        f"[{e['index']}] {name(e)} ({e['hp']} HP)" for e in state["enemies"]
    ))
    print("Agent chose:", json.dumps(move), flush=True)
    time.sleep(1)


def run_fight(agent, character, seed, ascension=0, verbose=False):
    """Start a clean engine for this seed and return one row of fight results."""
    seed = str(seed)
    # The game and random_move use separate random number generators.
    random.seed(seed)
    with open_engine() as send:
        send({
            "cmd": "start_run",
            "character": character,
            "ascension": ascension,
            "seed": seed,
            "lang": "en",
        })
        state = send({"cmd": "enter_room", "type": "combat"})
        if state.get("decision") != "combat_play":
            raise RuntimeError(f"Expected combat, got {state.get('decision')}")

        hp_start = state["player"]["hp"]
        decisions = 0
        while state.get("decision") == "combat_play":
            turn = state["round"]
            move = agent(state)
            if verbose:
                show_move(state, move)
            state = send(move)
            decisions += 1

    decision = state.get("decision")
    if decision in ("card_reward", "map_select"):
        won = True
    elif decision == "game_over":
        won = state["victory"]
    else:
        # A mid-fight prompt (e.g. card_select) is an unfinished fight.
        raise RuntimeError(f"Unexpected decision after {decisions} moves: {decision}")

    hp_end = state["player"]["hp"]
    return {
        "agent": agent.__name__,
        "character": character,
        "seed": seed,
        "ascension": ascension,
        "won": won,
        "starting_hp": hp_start,
        "ending_hp": hp_end,
        "hp_lost": hp_start - hp_end,
        "turns": turn,
        "decisions": decisions,
    }
