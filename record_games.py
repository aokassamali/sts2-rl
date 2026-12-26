"""Play Ironclad on Ascension 10 and record the best moves of a saved three-act network."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import tempfile

import torch

from sts2rl.agents.baseline import menu_offsets
from sts2rl.model import RunNet
from sts2rl.record import Recorder, name
from sts2rl.run_training import forward, in_fight, tree
from sts2rl.sim import RunSim


def load_network(checkpoint, which, device, sim):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    v = saved["vocabs"]
    if v != dict(cards=sim.card_vocab, enemies=sim.enemy_vocab, run=sim.run_vocab, encounters=sim.encounters):
        raise ValueError("The checkpoint and simulator vocabularies differ")
    net = RunNet(v["cards"], v["enemies"], v["run"], len(v["encounters"]),
                 width=saved["width"], layers=saved["layers"], heads=saved["heads"])
    net.load_state_dict(saved[which])
    return net.to(device).eval()


@torch.no_grad()
def play(sim, net, device, detail):
    """Yield (slot, line) as each game progresses, including slots reused by the server."""
    recorder = Recorder(sim)
    bosses = [[] for _ in range(sim.slots)]
    potions_used = [Counter() for _ in range(sim.slots)]
    counts = [0] * sim.slots
    obs = sim.reset()
    room, _ = menu_offsets(obs)
    first_potion = room - obs.run["potion_ids"].shape[1]
    while True:
        seeds = sim.current_seeds
        if all(seed is None for seed in seeds):
            break
        rows = [i for i, seed in enumerate(seeds) if seed is not None and obs.run["choice"][i]]
        moves = torch.zeros(sim.slots, dtype=torch.long)
        fighting = in_fight(obs, sim.run_vocab["choice"]).tolist()
        events = obs.run["event"].tolist()
        if rows:
            indices = torch.tensor(rows)
            active = obs if len(rows) == sim.slots else tree(lambda x: x.index_select(0, indices), obs)
            scores, values = forward(net, active, device)
            moves[indices] = scores.argmax(1).cpu()
            positions = obs.moves[0].gather(1, moves[:, None]).flatten().tolist()
            for i in rows:
                counts[i] += 1
                if fighting[i] and first_potion <= positions[i] < room:
                    potion = int(obs.run["potion_ids"][i, positions[i] - first_potion])
                    potions_used[i][recorder.names["potion"][potion]] += 1
            keep = [j for j, i in enumerate(rows) if detail == "full" or not fighting[i]]
            if keep:
                chances = scores[keep].double().softmax(1).tolist()
                for j, probabilities, value in zip(keep, chances, values[keep].tolist()):
                    i = rows[j]
                    yield i, recorder.decision(obs, i, seeds[i], counts[i], fighting[i],
                                               int(moves[i]), probabilities, value)

        obs, results = sim.step(moves)
        for i, result in enumerate(results):
            if result is None:
                continue
            if result.error:
                raise RuntimeError(result.error)
            details = sim.details[i]
            killed_by = None
            for data in details["fights"]:
                fight = recorder.fight(result.seed, data)
                if "boss" in fight:
                    bosses[i].append(fight["boss"])
                if not fight["won"]:
                    killed_by = name(data["killer"]) if data["killer"] else " and ".join(fight["enemies"])
                yield i, fight
            if not result.ended:
                continue
            if result.decisions != counts[i]:
                raise RuntimeError(f"Decision count mismatch for {result.seed}")
            if result.outcome == 3:
                killed_by = "Decision limit" if result.decisions >= 3000 else "Turn limit"
            elif result.outcome == 2 and not killed_by:
                killed_by = recorder.names["event"].get(events[i], "Outside combat")
            game = recorder.game(result, details["final"], bosses[i], killed_by)
            game["potions_used"] = dict(potions_used[i])
            yield i, game
            potions_used[i].clear()
            counts[i] = 0
            bosses[i] = []


def write_games(lines, seeds, output):
    """Stream a single gzip member in seed order, spooling games that run ahead to disk."""
    order = {s: i for i, s in enumerate(seeds)}
    if len(order) != len(seeds):
        raise ValueError("Expected distinct seeds")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        files = {}
        next_game = 0
        try:
            for slot, line in lines:
                if slot not in files:
                    files[slot] = (root / str(order[line["seed"]])).open("wb")
                files[slot].write(json.dumps(line, separators=(",", ":"), allow_nan=False).encode() + b"\n")
                if line["type"] == "game":
                    game = files.pop(slot)
                    game.close()
                    Path(game.name).rename(game.name + ".done")
                    while (ready := root / f"{next_game}.done").exists():
                        with ready.open("rb") as source:
                            shutil.copyfileobj(source, output)
                        ready.unlink()
                        next_game += 1
        finally:
            for game in files.values():
                game.close()
        if next_game != len(seeds):
            raise RuntimeError("Missing game results")


def record(checkpoint, out, seeds, *, which="average", detail="full", threads=1, device="cpu", slots=64):
    torch.set_num_threads(threads)
    with RunSim(seeds, slots=min(len(seeds), slots), threads=threads, acts=3, ascension=10, record=True) as sim:
        net = load_network(checkpoint, which, device, sim)
        with open(out, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as output:
            write_games(play(sim, net, device, detail), seeds, output)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seeds", nargs="+")
    group.add_argument("--first", type=positive, help="play test-0 through test-(N-1)")
    parser.add_argument("--which", choices=("average", "network"), default="average")
    parser.add_argument("--detail", choices=("full", "compact"), default="full")
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--slots", type=positive, default=64)
    args = parser.parse_args(argv)
    seeds = args.seeds or [f"test-{i}" for i in range(args.first)]
    record(args.checkpoint, args.out, seeds, which=args.which, detail=args.detail,
           threads=args.threads, device=args.device, slots=args.slots)


if __name__ == "__main__":
    main()
