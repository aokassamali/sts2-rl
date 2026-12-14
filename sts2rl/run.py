"""Play from the opening decision to victory or death in one engine process."""
import random
import time

from sts2rl.client import open_engine


def run_game(agent, character, seed, ascension=0, verbose=False):
    seed = str(seed)
    random.seed(seed)
    started = time.perf_counter()
    decisions = rooms = repeats = 0
    state = {}
    move = {
        "cmd": "start_run",
        "character": character,
        "ascension": ascension,
        "seed": seed,
        "lang": "en",
    }
    won = None
    error = ""

    try:
        with open_engine() as send:
            state = send(move)
            while state["decision"] != "game_over":
                if decisions >= 5000 or repeats >= 10:
                    raise RuntimeError(f"Run stalled after {decisions} decisions")

                move = agent(state)
                if verbose:
                    context = state.get("context", {})
                    hp = state.get("player", {}).get("hp", "?")
                    print(f"Act {context.get('act')} floor {context.get('floor')} | "
                          f"{context.get('room_type', '?')} | HP {hp} | "
                          f"{state['decision']} -> {move['action']} {move.get('args', {})}")

                next_state = send(move)
                decisions += 1
                repeats = repeats + 1 if next_state == state else 0
                if move["action"] == "select_map_node" and not repeats:
                    rooms += 1
                state = next_state

            if not isinstance(state.get("victory"), bool):
                raise ValueError("Missing victory flag at game over")
            won = state["victory"]

    except (RuntimeError, TimeoutError, BrokenPipeError, KeyError, ValueError, IndexError) as exc:
        # Keep the seed and last prompt for debugging. Only completed runs get a score.
        error = f"{type(exc).__name__}: {exc}"

    context = state.get("context", {})
    return {
        "agent": agent.__name__,
        "character": character,
        "seed": seed,
        "ascension": ascension,
        "won": won,
        "act": state.get("act", context.get("act")),
        "floor_in_act": state.get("floor", context.get("floor")),
        "room_type": context.get("room_type"),
        "rooms_entered": rooms,
        "ending_hp": state.get("player", {}).get("hp"),
        "decisions": decisions,
        "seconds": round(time.perf_counter() - started, 3),
        "last_decision": state.get("decision"),
        "last_action": move.get("action", move["cmd"]),
        "error": error,
    }
