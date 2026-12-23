"""Play random runs and repeat the first batch with different slots and workers.

    check_runs.py 1000
    check_runs.py 1000 --acts 3 --ascension 10 --high-hp

Normal runs favor playing a card or potion as in check_decks.py. High-HP runs
choose uniformly, including end turn, to exercise long fights and large piles.
"""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import random
import tempfile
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
    room = potion + obs.run["potion_ids"].shape[1]
    option = room + obs.run["room_types"].shape[1]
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


def measure(obs, peaks, kinds):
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
    zone = obs.zone.numpy()
    for name, cards in (("hand", zone == 1), ("removal", zone == 3),
                        ("upgrade", (zone == 2) & (obs.run["choice"].numpy()[:, None] == kinds["rest"]))):
        peaks[name] = max(peaks[name], cards.sum(axis=1).max())


def play(n, hp, slots, threads, repeat, report=True, acts=1, coverage=None, ascension=0):
    # Trace the first occupant of each repeated slot, including every tensor and result.
    traces = [hashlib.blake2b() for _ in range(repeat)]
    active = set(range(repeat))
    rng = [random.Random(i) for i in range(n)]
    peaks, outcomes, floors = Counter(), Counter(), Counter()
    choices = np.zeros(acts + 1, dtype=int)
    reached, cleared, stalled = Counter(), Counter(), Counter()
    finished = decisions = 0
    cutoffs = Counter()
    longest = None
    seeds = ((str(i), hp) for i in range(n))
    with RunSim(seeds, slots=slots, threads=threads, acts=acts, coverage=coverage, ascension=ascension) as sim:
        kinds = sim.run_vocab["choice"]
        counts = np.zeros(len(kinds), dtype=int)
        start = time.perf_counter()
        obs = sim.reset()
        while finished < n:
            count, offset = check_moves(obs, kinds)
            peaks["moves"] = max(peaks["moves"], (count + offset).max())
            peaks["legal"] = max(peaks["legal"], count.max())
            measure(obs, peaks, kinds)
            kind = obs.run["choice"].numpy()
            act = obs.run["act"].numpy()
            counts += np.bincount(kind, minlength=len(kinds))
            choices += np.bincount(act[kind != 0], minlength=acts + 1)
            if active:
                tensors = (*obs.cards, *obs.piles, obs.copies, *obs.enemies.values(), *obs.player,
                           *obs.moves, obs.choosing, obs.source, obs.zone, obs.picked, obs.picks,
                           *obs.run.values())
                for tensor in tensors:
                    array = tensor.numpy()
                    for i in active:
                        traces[i].update(array[i].tobytes())
            fight = kind == kinds["fight"]
            moves = []
            for seed, c, first, playing in zip(sim.current_seeds, count.tolist(), offset.tolist(), fight.tolist()):
                if seed is None:
                    moves.append(0)
                    continue
                r = rng[int(seed)]
                if not hp and playing and c > 1 and r.random() < 0.95:
                    moves.append(r.randrange(1, c))
                else:
                    moves.append(r.randrange(c) + first)
            obs, results = sim.step(moves)
            current = obs.run["act"].tolist()
            for i, result in enumerate(results):
                if not result:
                    continue
                if i in active:
                    traces[i].update(repr(result).encode())
                if result.error:
                    print(result, flush=True)
                if not (1 <= result.act <= acts and result.act - 1 <= result.bosses_beaten <= result.act):
                    raise AssertionError(result)
                if not result.ended and result.act != current[i]:
                    raise AssertionError(result)
                if result.ended:
                    if (result.outcome == 1) != (result.bosses_beaten == acts):
                        raise AssertionError(result)
                    reached.update(range(1, result.act + 1))
                    cleared.update(range(1, result.bosses_beaten + 1))
                    if result.outcome == 3:
                        stalled[result.act] += 1
                        cutoffs["decisions" if result.decisions == 3000 else "rounds"] += 1
                    active.discard(i)
                    outcomes[result.outcome] += 1
                    floors[result.floor] += 1
                    decisions += result.decisions
                    finished += 1
                    if report and acts > 1 and finished % 250 == 0 and finished < n:
                        print(f"finished={finished}/{n} errors={outcomes[4]} stalled={outcomes[3]}", flush=True)
                    if longest is None or result.decisions > longest.decisions:
                        longest = result
        seconds = time.perf_counter() - start
    if decisions != counts[1:].sum() or decisions != choices[1:].sum():
        raise AssertionError("Decision count differs from the choices sent")
    if report:
        print(f"runs={finished} hp={hp or 'normal'} ascension={ascension} won={outcomes[1]} lost={outcomes[2]} "
              f"stalled={outcomes[3]} errors={outcomes[4]} "
              f"slots={slots} threads={threads} choices={decisions} seconds={seconds:.3f} "
              f"choices/s={decisions/seconds:.1f} runs/s={finished/seconds:.2f}")
        print(f"longest seed={longest.seed} floor={longest.floor} decisions={longest.decisions}")
        print("floors", " ".join(f"{floor}={floors[floor]}" for floor in sorted(floors)))
        print("choices", " ".join(f"{k}={counts[i]}" for k, i in kinds.items() if i))
        print("max", " ".join(f"{k}={v}" for k, v in peaks.items()), flush=True)
        for a in range(1, acts + 1):
            average = choices[a] / reached[a] if reached[a] else 0
            print(f"act={a} reached={reached[a]} cleared={cleared[a]} stalled={stalled[a]} "
                  f"choices={choices[a]} per_visit={average:.1f}")
        if cutoffs:
            print("cutoffs", dict(cutoffs))
        if coverage:
            print(coverage.read_text(), end="")
    if outcomes[4]:
        raise AssertionError(f"{outcomes[4]} server errors")
    return [t.digest() for t in traces]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=int, default=1000, nargs="?")
    parser.add_argument("--high-hp", action="store_true")
    parser.add_argument("--acts", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--ascension", type=int, choices=range(11), default=0)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    hp = 99999 if args.high_hp else 0
    repeat = min(args.runs, 16)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "coverage" if args.acts > 1 else None
        traces = play(args.runs, hp, 64, 1, repeat, acts=args.acts, coverage=path, ascension=args.ascension)
    threads = min(2, len(os.sched_getaffinity(0)))
    if threads == 1:
        print("repeat uses 1 thread because only 1 CPU is allowed", flush=True)
    again = play(repeat, hp, 16, threads, repeat, report=False, acts=args.acts, ascension=args.ascension)
    for i, (a, b) in enumerate(zip(traces, again)):
        if a != b:
            raise AssertionError(f"Determinism mismatch for seed={i}")
    print(f"determinism runs={repeat} slots=64,16 threads=1,{threads} mismatches=0")


if __name__ == "__main__":
    main()
