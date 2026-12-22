"""Check the batched server against the recordings and exercise all Act 1 groups."""
from collections import Counter
import json
import os
from pathlib import Path
import random
import time

import numpy as np

from compare_sims import RESULTS, first_difference, power_names
from sts2rl.sim import FightSim


WARMUP_STEPS = 1024


def state(obs, labels, names):
    def powers(ids, amounts, player=False):
        result = []
        for i, amount in zip(ids, amounts):
            if not i:
                continue
            key = labels["power"][i]
            if player:
                result.append(dict(name=names[key.split(".")[1]], amount=int(amount)))
            else:
                result.append(dict(id=key, amount=int(amount)))
        return result

    ids, _, targets, numbers, _, _ = (x[0].tolist() for x in obs.cards)
    hand = [dict(id=labels["card"][i], target_type=labels["target"][target],
                 cost=int(cost), upgraded=bool(upgraded), can_play=bool(playable))
            for i, target, (cost, upgraded, playable) in zip(ids, targets, numbers) if i]
    enemies = []
    e = {k: v[0].tolist() for k, v in obs.enemies.items()}
    for j, i in enumerate(e["enemy_ids"]):
        if not i:
            continue
        hp, max_hp, block = map(int, e["enemy_stats"][j])
        intents = [dict(type=labels["intent"][kind], damage=int(d) if h else None,
                        hits=int(h) if h else None)
                   for kind, d, h in zip(e["intent_ids"][j], e["intent_damage"][j],
                                         e["intent_hits"][j]) if kind]
        enemies.append(dict(id=labels["enemy"][i], hp=hp, max_hp=max_hp, block=block,
                            intents=intents, powers=powers(e["power_ids"][j], e["power_amounts"][j])))
    stats, ids, amounts = obs.player
    p = stats[0].tolist()
    hp, max_hp, block = (round(x * 100) for x in p[:3])
    player = dict(hp=hp, max_hp=max_hp, block=block,
                  powers=powers(ids[0, 0].tolist(), amounts[0, 0].tolist(), True))
    draw, discard, _ = obs.copies[0].sum(dim=1).tolist()
    return dict(round=round(p[8] * 10), energy=round(p[5] * 3), max_energy=round(p[6] * 3),
                hand=hand, enemies=enemies, player=player,
                draw_pile_count=int(draw), discard_pile_count=int(discard))


def move_index(obs, move):
    if move["action"] == "end_turn":
        return 0
    args = move["args"]
    card = 1 + args["card_index"]
    target = 1 + obs.cards[0].shape[1] + args["target_index"] if "target_index" in args else 0
    cards, targets, mask = (x[0].numpy() for x in obs.moves)
    index, = np.flatnonzero((cards == card) & (targets == target) & mask)
    return index


def recordings():
    files = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*_*.json"))]
    fights = [f for f in files if not f.get("error")]
    if not fights:
        raise RuntimeError("No usable recordings")
    recorded = ((f["encounter"], f["seed"], f["hp"]) for f in fights)
    names = power_names()
    decisions = 0
    with FightSim([], slots=1, fights=recorded) as sim:
        labels = {k: list(v) for k, v in (sim.card_vocab | sim.enemy_vocab).items()}
        obs = sim.reset()
        for number, f in enumerate(fights):
            for i, (saved, move) in enumerate(zip(f["states"], f["moves"], strict=True), 1):
                where = f"{f['encounter']} seed={f['seed']} decision={i}"
                actual = state(obs, labels, names)
                diff = first_difference(saved, actual)
                if diff:
                    raise AssertionError(f"{where} {diff}")
                obs, (result,) = sim.step([move_index(obs, move)])
                decisions += 1
                if (result.number, result.encounter, result.seed, result.decisions, result.ended) != (
                        number, f["encounter"], f["seed"], i, i == len(f["moves"])):
                    raise AssertionError(f"{where} {result}")
            final = dict(won=result.outcome == 1, hp=result.hp, turns=result.turns)
            if result.outcome not in (1, 2) or final != f["result"] or result.max_hp != f["hp"]:
                raise AssertionError(f"{where} expected {f['result']}, got {result}")
        print(f"recordings fights={len(fights)} decisions={decisions} "
              f"skipped_cli_errors={len(files) - len(fights)} mismatches=0", flush=True)
        return sim.encounters


def inputs(groups, count):
    return ((groups[i % len(groups)], str(i), 80) for i in range(count))


def arrays(obs):
    tensors = (*obs.cards, *obs.piles, obs.copies, *obs.enemies.values(), *obs.player, *obs.moves,
               obs.choosing, obs.source, obs.zone, obs.picked, obs.picks)
    return tuple(t.numpy().tobytes() for t in tensors)


def repeat(groups, slots):
    rng = [random.Random(i) for i in range(64)]
    frames, finished = [], {}
    with FightSim(groups, slots=slots, fights=inputs(groups, 64)) as sim:
        obs = sim.reset()
        if slots == 64:
            frames.append((arrays(obs), []))
        while len(finished) < 64:
            masks = obs.moves[2].numpy()
            moves = [rng[i if slots == 64 else len(finished)].choice(np.flatnonzero(mask))
                     for i, mask in enumerate(masks)]
            obs, results = sim.step(moves)
            if slots == 64:
                frames.append((arrays(obs), results))
            for r in results:
                if r and r.ended:
                    if r.outcome not in (1, 2):
                        raise AssertionError(r)
                    finished[r.number] = r
    return frames, finished


def determinism(groups):
    frames, finished = repeat(groups, 64)
    if (frames, finished) != repeat(groups, 64) or finished != repeat(groups, 1)[1]:
        raise AssertionError("Determinism mismatch")
    print(f"determinism fights={len(finished)} decisions={sum(r.decisions for r in finished.values())} "
          f"frames={len(frames)} slots=64,64,1 mismatches=0", flush=True)


def server_cpu(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().split()
    return (int(fields[13]) + int(fields[14])) / os.sysconf("SC_CLK_TCK")


def random_fights(groups, count, random_loadout=False):
    rng = np.random.default_rng(0)
    outcomes = Counter()
    failures = []
    peaks = np.zeros(6, dtype=int)
    choices = decisions = finished = steps = 0
    speed = None
    with FightSim(groups, fights=inputs(groups, count), random_loadout=random_loadout,
                  max_cards=32 if random_loadout else 10) as sim:
        cpu = server_cpu(sim.process.pid)
        start = time.perf_counter()
        obs = sim.reset()
        while finished < count:
            sizes = (obs.cards[0], obs.enemies["enemy_ids"], obs.enemies["intent_ids"],
                     obs.enemies["power_ids"], obs.player[1], obs.piles[0])
            peaks = np.maximum(peaks, [np.count_nonzero(t.numpy(), axis=-1).max() for t in sizes])
            choices += int(obs.choosing.numpy().sum())
            mask = obs.moves[2].numpy()
            # Legal indices are contiguous, starting at 1 during mandatory picks.
            moves = rng.integers(mask.sum(axis=1)) + ~mask[:, 0]
            obs, results = sim.step(moves)
            steps += 1
            for r in results:
                if r and r.ended:
                    outcomes[r.outcome] += 1
                    finished += 1
                    decisions += r.decisions
                    if r.outcome >= 3:
                        failures.append(r.error or str(r))
            # Time full batches after .NET has warmed up and before any slots go idle.
            if steps == WARMUP_STEPS:
                warm = time.perf_counter()
            if steps > WARMUP_STEPS and speed is None and finished >= count - 2 * sim.slots:
                speed = ((steps - WARMUP_STEPS) * sim.slots, time.perf_counter() - warm)
        wall = time.perf_counter() - start
        cpu = server_cpu(sim.process.pid) - cpu
    label = "random_loadout" if random_loadout else "starter"
    print(f"{label} groups={len(groups)} fights={finished} decisions={decisions} "
          f"won={outcomes[1]} lost={outcomes[2]} choices={choices} errors={outcomes[4]} "
          f"cutoffs={outcomes[3]} overall_decisions/s={decisions / wall:.1f} "
          f"max_cards/enemies/intents/enemy_powers/player_powers/pile_cards="
          + "/".join(map(str, peaks)) + "".join(f" [{reason}]" for reason in failures), flush=True)
    return not failures, cpu, wall, speed


def main():
    groups = recordings()
    determinism(groups)
    starter, cpu, wall, (decisions, elapsed) = random_fights(groups, 10_000)
    loadout, *_ = random_fights(groups, 1_000, random_loadout=True)
    print(f"cpu threads=1 cpu_s={cpu:.3f} wall_s={wall:.3f} ratio={cpu/wall:.4f} limit=1.05")
    print(f"speed slots=64 threads=1 warmup_batches={WARMUP_STEPS} "
          f"decisions={decisions} seconds={elapsed:.3f} "
          f"decisions/s={decisions/elapsed:.1f} goal=4500")
    if not (starter and loadout and cpu / wall <= 1.05 and decisions / elapsed >= 4500):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
