"""Play random Act 1 runs and repeat the first batch with different slots and workers.

    check_runs.py 1000
    check_runs.py 200 --high-hp

Normal runs favor playing a card or potion as in check_decks.py. High-HP runs
choose uniformly, including end turn, to exercise long fights and large piles.
"""
import argparse
from collections import Counter
import hashlib
import os
import random
import time

import numpy as np

from sts2rl.sim import RunSim


def check_moves(obs, kinds):
    pos, target, mask = (x.numpy() for x in obs.moves)
    choice = obs.run["choice"].numpy()
    count = mask.sum(axis=1)
    fight = choice == kinds["fight"]
    pick = choice == kinds["card_pick"]
    zero = np.isin(choice, [0, kinds["fight"], kinds["card_reward"], kinds["shop"],
                            kinds["treasure"], kinds["other_reward"]])
    if (not count.all() or (mask[:, 1:] != (pos[:, 1:] != 0)).any()
            or pos[:, 0].any() or target[:, 0].any() or target[~mask].any()
            or (mask[:, 2:] & ~mask[:, 1:-1]).any()
            or (mask[~pick, 0] != zero[~pick]).any() or (pick != obs.choosing.numpy()).any()):
        raise AssertionError("Invalid move mask or move 0")
    live = fight | (pick & obs.enemies["enemy_ids"].numpy().any(axis=1))
    if ((choice != 0) & ~live & (count < 2)).any():
        raise AssertionError("Forced choice outside a fight")
    for key in ("asked_key", "asked_relic"):
        if obs.run[key].numpy()[~pick | live].any():
            raise AssertionError(f"{key} outside an out-of-combat card pick")
    if obs.run["card_enchants"].numpy()[obs.cards[0].numpy() == 0].any():
        raise AssertionError("Enchantment on an empty card slot")
    event_option = (choice[:, None] == kinds["event"]) & (obs.run["option_kinds"].numpy() != 0)
    for key in ("option_gold", "option_hp", "option_max_hp"):
        if obs.run[key].numpy()[~event_option].any():
            raise AssertionError(f"{key} outside an event option")
    cards = obs.cards[0].shape[1]
    enemies = obs.enemies["enemy_ids"].numpy()
    potion = cards + 1 + enemies.shape[1] + 3
    room = potion + 8
    option = room + 7
    rows, moves = np.nonzero(mask[:, 1:])
    x, y = pos[rows, moves + 1], target[rows, moves + 1]
    for lo, ids, allowed in (
        (1, obs.cards[0], fight | pick | (choice == kinds["card_reward"])
         | (choice == kinds["rest"]) | (choice == kinds["shop"])),
        (potion, obs.run["potion_ids"], fight),
        (room, obs.run["room_types"], choice == kinds["map"]),
        (option, obs.run["option_kinds"], ~fight & (choice != kinds["map"])),
    ):
        use = (lo <= x) & (x < lo + ids.shape[1])
        if not allowed[rows[use]].all() or not ids.numpy()[rows[use], x[use] - lo].all():
            raise AssertionError(f"Move points at an unavailable slot, start={lo}")
    using_card = (x >= 1) & (x <= cards)
    r, c = rows[using_card], x[using_card] - 1
    if (obs.picked.numpy()[r, c].any() or obs.run["bundle"].numpy()[r, c].any()
            or (fight[r] & (obs.cards[3].numpy()[r, c, 2] == 0)).any()):
        raise AssertionError("Move uses a picked, bundled or unplayable card")
    aimed = y != 0
    if ((x < 1) | ((cards < x) & (x < potion)) | (x >= option + 16)).any() or (
            not fight[rows[aimed]].all() or (y[aimed] <= cards).any()
            or (y[aimed] > cards + enemies.shape[1]).any()
            or not enemies[rows[aimed], y[aimed] - cards - 1].all()):
        raise AssertionError("Invalid move position or target")
    return count, ~mask[:, 0]


def measure(obs, peaks):
    sizes = dict(cards=obs.cards[0], effects=obs.cards[4], pile_cards=obs.piles[0],
                 pile_effects=obs.piles[4], enemies=obs.enemies["enemy_ids"],
                 intents=obs.enemies["intent_ids"], enemy_powers=obs.enemies["power_ids"],
                 player_powers=obs.player[1], relics=obs.run["relic_ids"],
                 potions=obs.run["potion_ids"], rooms=obs.run["room_types"],
                 options=obs.run["option_kinds"], bundle_cards=obs.run["bundle"])
    for key in ("relic_counters", "option_keys", "option_relics", "option_potions",
                "option_prices", "card_prices", "card_enchants", "option_gold", "option_hp", "option_max_hp"):
        sizes[key] = obs.run[key]
    for name, values in sizes.items():
        peaks[name] = max(peaks[name], np.count_nonzero(values.numpy(), axis=-1).max())
    peaks["potion_slots"] = max(peaks["potion_slots"], obs.run["potion_slots"].numpy().max())


def play(n, hp, slots, threads, repeat, report=True):
    # Trace the first occupant of each repeated slot, including every tensor and result.
    traces = [hashlib.blake2b() for _ in range(repeat)]
    active = set(range(repeat))
    rng = [random.Random(i) for i in range(slots)]
    peaks, outcomes, floors = Counter(), Counter(), Counter()
    finished = decisions = 0
    longest = None
    seeds = ((str(i), hp) for i in range(n))
    with RunSim(seeds, slots=slots, threads=threads) as sim:
        kinds = sim.run_vocab["choice"]
        counts = np.zeros(len(kinds), dtype=int)
        start = time.perf_counter()
        obs = sim.reset()
        while finished < n:
            count, offset = check_moves(obs, kinds)
            peaks["moves"] = max(peaks["moves"], (count + offset).max())
            measure(obs, peaks)
            counts += np.bincount(obs.run["choice"].numpy(), minlength=len(kinds))
            if active:
                tensors = (*obs.cards, *obs.piles, obs.copies, *obs.enemies.values(), *obs.player,
                           *obs.moves, obs.choosing, obs.source, obs.zone, obs.picked, obs.picks,
                           *obs.run.values())
                for tensor in tensors:
                    array = tensor.numpy()
                    for i in active:
                        traces[i].update(array[i].tobytes())
            fight = obs.run["choice"].numpy() == kinds["fight"]
            moves = []
            for r, c, first, playing in zip(rng, count.tolist(), offset.tolist(), fight.tolist()):
                if not hp and playing and c > 1 and r.random() < 0.95:
                    moves.append(r.randrange(1, c))
                else:
                    moves.append(r.randrange(c) + first)
            obs, results = sim.step(moves)
            for i, result in enumerate(results):
                if not result:
                    continue
                if i in active:
                    traces[i].update(repr(result).encode())
                if result.ended:
                    if result.outcome not in (1, 2):
                        raise AssertionError(result)
                    active.discard(i)
                    outcomes[result.outcome] += 1
                    floors[result.floor] += 1
                    decisions += result.decisions
                    finished += 1
                    if longest is None or result.decisions > longest.decisions:
                        longest = result
        seconds = time.perf_counter() - start
    if decisions != counts[1:].sum():
        raise AssertionError("Decision count differs from the choices sent")
    if report:
        print(f"runs={finished} hp={hp or 'normal'} won={outcomes[1]} lost={outcomes[2]} errors=0 "
              f"slots={slots} threads={threads} choices={decisions} seconds={seconds:.3f} "
              f"choices/s={decisions/seconds:.1f} runs/s={finished/seconds:.2f}")
        print(f"longest seed={longest.seed} floor={longest.floor} decisions={longest.decisions}")
        print("floors", " ".join(f"{floor}={floors[floor]}" for floor in sorted(floors)))
        print("choices", " ".join(f"{k}={counts[i]}" for k, i in kinds.items() if i))
        print("max", " ".join(f"{k}={v}" for k, v in peaks.items()), flush=True)
    return [t.digest() for t in traces]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=int, default=1000, nargs="?")
    parser.add_argument("--high-hp", action="store_true")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    hp = 99999 if args.high_hp else 0
    repeat = min(args.runs, 16)
    traces = play(args.runs, hp, 64, 1, repeat)
    threads = min(2, len(os.sched_getaffinity(0)))
    if threads == 1:
        print("repeat uses 1 thread because only 1 CPU is allowed", flush=True)
    again = play(repeat, hp, 16, threads, repeat, report=False)
    for i, (a, b) in enumerate(zip(traces, again)):
        if a != b:
            raise AssertionError(f"Determinism mismatch for seed={i}")
    print(f"determinism runs={repeat} slots=64,16 threads=1,{threads} mismatches=0")


if __name__ == "__main__":
    main()
