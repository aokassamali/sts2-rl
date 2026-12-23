"""Check the Act 1 policy in the installed game, running one engine at a time.

    python compare_policy.py

Cache the simulator frames first. Send a command only after checking the
corresponding real screen against the frame that the network played.
"""
import json
import time

import numpy as np
import torch

import compare_runs as cr
from sts2rl.agents.run_agent import action
from sts2rl.model import RunNet
from sts2rl.run_training import forward
from sts2rl.sim import RunSim, _observation


FOLDER = cr.ROOT / "results/accuracy_acts/act1"
CHECKPOINT = cr.ROOT / "results/training/act1/rate-1e-3/checkpoint.pt"


class Trace(RunSim):
    def _exchange(self, moves=None):
        self.raw = super()._exchange(moves)
        return self.raw


@torch.inference_mode()
def trace(seeds):
    with Trace(seeds, slots=1, max_decisions=3000) as sim:
        saved = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
        vocabs = dict(cards=sim.card_vocab, enemies=sim.enemy_vocab, run=sim.run_vocab, encounters=sim.encounters)
        if saved["vocabs"] != vocabs:
            raise ValueError("Checkpoint and simulator vocabularies differ")
        net = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters))
        net.load_state_dict(saved["network"])
        net.eval()
        labels = {k: list(v) for k, v in (sim.card_vocab | sim.enemy_vocab | sim.run_vocab).items()}
        cr.save(FOLDER / "labels.json", dict(labels=labels, encounters=sim.encounters))
        obs = sim.reset()
        for seed in seeds:
            rows, moves = [], []
            while True:
                rows.append(sim.raw)
                move = forward(net, obs, "cpu")[0].argmax(1).item()
                moves.append(move)
                obs, (result,) = sim.step([move])
                if result.ended:
                    break
            assert result.seed == seed
            np.savez_compressed(FOLDER / (seed + ".npz"), rows=np.array(rows), moves=moves,
                                result=json.dumps(result._asdict()))


def actions(state, rooms):
    """Index CLI commands by the same identities as the replay comparator."""
    kind = state["decision"]
    if kind == "combat_play":
        commands = cr.fight_moves(state)
    elif kind == "map_select":
        commands = [action("select_map_node", **cr.fields(node, "col", "row")) for node in state["choices"]]
    elif kind == "event_choice":
        commands = [action("choose_option", option_index=o["index"]) for o in state["options"]]
    elif kind == "card_reward":
        commands = [action("select_card_reward", card_index=c["index"]) for c in state["cards"]]
        if state["can_skip"]:
            commands.append(action("skip_card_reward"))
        commands.extend(dict(cmd="alternative", key=k) for k in state.get("alternatives", []))
    elif kind == "treasure":
        commands = [dict(cmd="treasure", index=i) for i in range(-1, len(state["relics"]))]
    elif kind == "bundle_select":
        commands = [action("select_bundle", bundle_index=b["index"]) for b in state["bundles"]]
    elif kind == "shop":
        commands = cr.stock(state)
    elif kind == "rest_site":
        commands = [action("choose_option", option_index=o["index"]) for o in state["options"] if o["is_enabled"]]
    else:
        raise ValueError(f"Unknown choice {kind}")

    named = {}
    for move in commands:
        smith = kind == "rest_site" and state["options"][move["args"]["option_index"]]["option_id"] == "SMITH"
        if smith or move.get("action") == "remove_card":
            cards = [c for c in state["player"]["deck"] if c["upgradable" if smith else "removable"]]
            options = cr.deck_options(cards, 0 if smith else state["card_removal_cost"],
                                      "card" if smith else "remove_card")
            for c in cards:
                named.setdefault(options[cr.face(c)], (move, cr.face(c)))
            continue
        label, items, selected = cr.menu(dict(state=state, move=move), None, rooms)
        if label != "event" or selected[-1]:
            named.setdefault(selected, (move, None))
    if kind == "rest_site":
        return "rest", list(named), named
    return label, items, named


def play(seed, labels, encounters, names):
    with np.load(FOLDER / (seed + ".npz")) as frames:
        rows, moves = frames["rows"], frames["moves"]
        result = json.loads(str(frames["result"]))
    run = dict(seed=seed, hp=0, steps=[], result=None)
    steps = run["steps"]
    index = 0

    def choose(kind, items, limits=None):
        nonlocal index
        if index >= len(rows):
            raise cr.Difference(("early end", kind, result))
        obs = _observation(rows[index])
        available = cr.check_prompt(obs, labels, names, encounters, steps, len(steps)-1, rooms, kind, items, limits)
        selected = [item for item, i in available.items() if i == moves[index]]
        if len(selected) != 1:
            raise cr.Difference(("no unique action", selected, int(moves[index])))
        index += 1
        return selected[0]

    try:
        with cr.open_engine(cr.DLL) as send:
            state = send(dict(cmd="start_run", character="Ironclad", ascension=0, seed=seed, lang="en"))
            run["map"] = send(dict(cmd="get_map"))
            types = labels["room_type"][1:]
            graph = cr.Map(run["map"], types)
            pos = cr.coord(run["map"]["current_coord"])
            while True:
                ctx, kind = state["context"], state["decision"]
                if kind == "game_over" or (ctx["room_type"] == "Boss" and kind == "card_reward"
                                          and not state.get("from_event")):
                    run["end"] = cr.compact(state)
                    real = dict(won=state.get("victory", True), floor=ctx["floor"],
                                **cr.fields(state["player"], "hp", "max_hp"))
                    final = dict(won=result["outcome"] == 1, **cr.fields(result, "floor", "hp", "max_hp"))
                    if index != len(rows) or result["outcome"] not in (1, 2) or real != final:
                        raise cr.Difference(("result", real, result))
                    run["result"] = real
                    break
                step = dict(state=cr.compact(state))
                steps.append(step)
                if kind == "map_select":
                    step["map"] = send(dict(cmd="get_map"))
                    graph = cr.Map(step["map"], types)
                    if cr.coord(step["map"]["current_coord"]) != pos:
                        raise cr.Difference(("get_map position", pos, step["map"]["current_coord"]))
                rooms = graph.rooms(pos, state["player"])
                if kind == "map_select":
                    offered = {cr.coord(n): cr.room_type(n) for n in state["choices"]}
                    expected = {p: r[0] for p, r in rooms.items()}
                    if offered != expected:
                        raise cr.Difference(("get_map rooms", list(offered.items()), list(expected.items())))
                if kind == "card_select":
                    remaining = dict(enumerate(state["cards"]))
                    low, high = state["min_select"], min(len(remaining), state["max_select"])
                    picks = []
                    while len(picks) < high:
                        options = cr.pick_options(state, remaining, len(picks))
                        if ((low == len(state["cards"]) and not state.get("cancelable")) or
                                (len(options) == 1 and "hand" not in state)):
                            selected = next(iter(options))
                        else:
                            selected = choose("card_pick", list(options), (low, high))
                        if selected == cr.SKIP:
                            break
                        picks.append(options[selected])
                        del remaining[picks[-1]]
                    move = action("select_cards", indices=",".join(map(str, picks))) if picks else action("skip_select")
                    card = None
                else:
                    label, items, named = actions(state, rooms)
                    key = choose(label, items) if label == "fight" or len(named) > 1 else next(iter(named))
                    move, card = named[key]
                step["move"] = move
                if kind == "map_select":
                    pos = cr.coord(move["args"])
                state = send(move)
                if card and state["decision"] == "card_select":
                    picked = next(c["index"] for c in state["cards"] if cr.face(c) == card)
                    select = action("select_cards", indices=str(picked))
                    steps.append(dict(state=cr.compact(state), move=select))
                    state = send(select)
    except Exception as exc:
        run["error"] = str(exc)[:600]
        run["choice"] = index + 1
        if index < len(rows):
            run["sim"] = {k: rows[index][k][0].tolist() for k in rows.dtype.names if k != "error"}
            run["move_index"] = int(moves[index])
        run["sim_result"] = result
    cr.save(FOLDER / (seed + ".json.gz"), run)
    return run


def main():
    torch.set_num_threads(1)
    FOLDER.mkdir(parents=True, exist_ok=True)
    seeds = [f"real-{i}" for i in range(50)]
    cr.build_observer()
    trace(seeds)
    check(seeds)


def check(seeds):
    info = json.loads((FOLDER / "labels.json").read_text())
    names = cr.power_names()
    for name in info["labels"]["power"][2:]:
        key = name.split(".")[1]
        names.setdefault(key, key + ".title")
    start = time.monotonic()
    won = matched = 0
    for seed in seeds:
        run = play(seed, **info, names=names)
        if run["result"]:
            matched += 1
            won += run["result"]["won"]
        print(seed, len(run["steps"]), run["result"] or run["error"][:240],
              round(time.monotonic()-start, 1), flush=True)
    print(f"matched={matched}/{len(seeds)} wins={won}/{matched} unfinished={len(seeds)-matched}")


if __name__ == "__main__":
    main()
