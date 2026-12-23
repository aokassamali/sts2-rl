"""Measure Act 1 clears on fixed seeds, one CPU core and one simulator.

    taskset -c 0 python score_runs.py --tune
    taskset -c 0 python score_runs.py --test
"""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
from statistics import mean
import time

import torch

from sts2rl.agents.baseline import Baseline
from sts2rl.agents.rules import CHOSEN, Rules
from sts2rl.sim import RunSim


OUTPUT = Path(__file__).parent / "results/act1_baseline"
TEST_SEEDS = tuple(f"test-{i}" for i in range(1000))
TUNE_SEEDS = tuple(f"tune-{i}" for i in range(300))


@dataclass
class Run:
    seed: str
    boss: str = ""
    boss_hp: int | None = None
    boss_max_hp: int | None = None
    floor: int = 0
    decisions: int = 0
    won: bool = False
    enemy: str = ""
    cutoff: str = ""
    error: str | None = None


@dataclass
class FullRun(Run):
    act: int = 1
    bosses_beaten: int = 0


def play(seeds, make_player, slots=64, max_decisions=3000, max_rounds=150, acts=1, ascension=0):
    """make_player(sim) returns a callable (observation, active seeds) -> move per slot."""
    result = FullRun if acts > 1 else Run
    runs = {s: result(s) for s in seeds}
    if len(runs) != len(seeds):
        raise ValueError("Expected distinct seeds")
    with RunSim(seeds, slots=min(len(seeds), slots), max_decisions=max_decisions, acts=acts,
                ascension=ascension) as sim:
        choose = make_player(sim)
        monsters = [s.removeprefix("MONSTER.") for s in sim.enemy_vocab["enemy"]]
        events = list(sim.run_vocab["event"])
        obs = sim.reset()
        finished = 0
        while finished < len(runs):
            active = sim.current_seeds
            stats = obs.player[0].numpy()
            enemies = obs.enemies["enemy_ids"].numpy()
            bosses = obs.run["boss"].tolist()
            for i, seed in enumerate(active):
                if seed is None:
                    continue
                run = runs[seed]
                if run.cutoff:
                    active[i] = None
                    continue
                if not run.boss and bosses[i]:
                    run.boss = sim.encounters[bosses[i] - 1]
                floor = round(stats[i, 11] * 50)
                if enemies[i, 0] or stats[i, 8]:
                    # Retain the opening group even when enemies die or summon allies.
                    if run.floor != floor or not run.enemy:
                        run.enemy = "+".join(sorted(monsters[e] for e in enemies[i] if e))
                    if floor == 17 and run.boss_hp is None:
                        run.boss_hp = round(stats[i, 0] * 100)
                        run.boss_max_hp = round(stats[i, 1] * 100)
                        run.enemy = run.boss
                else:
                    run.enemy = ""
                run.floor = floor
                if round(stats[i, 8] * 10) > max_rounds:
                    # Already lost. Drain the slot with its first legal moves
                    # until the server recycles it, without running the player.
                    run.cutoff = "rounds"
                    active[i] = None
            moves = choose(obs, active)
            previous = obs
            obs, results = sim.step(moves)
            for i, r in enumerate(results):
                if r is None:
                    continue
                finished += r.ended
                run = runs[r.seed]
                if run.cutoff:
                    continue
                if acts > 1:
                    run.act, run.bosses_beaten = r.act, r.bosses_beaten
                run.decisions = r.decisions
                if not r.ended:
                    continue
                run.error = r.error
                run.floor = r.floor
                run.won = r.outcome == 1
                if r.outcome == 3:
                    run.cutoff = "choices"
                if r.outcome == 2 and not run.enemy:
                    event = int(previous.run["event"][i])
                    run.enemy = events[event] if event else "outside_combat"
    return list(runs.values())


def report(runs):
    errors = [r.error for r in runs if r.error]
    for error in errors:
        print("simulator error", error)
    runs = [r for r in runs if not r.error]
    n = len(runs)
    if not n:
        raise RuntimeError("No completed runs")
    won = sum(r.won for r in runs)
    p = won / n
    se = math.sqrt(p * (1 - p) / n)
    hp = [r.boss_hp for r in runs if r.boss_hp is not None]
    print(f"runs={n} errors={len(errors)} clears={won} rate={p:.2%} se={se:.2%} floor={mean(r.floor for r in runs):.2f} "
          f"reached={len(hp)} boss_hp={mean(hp) if hp else 0:.2f} "
          f"choices={sum(r.decisions for r in runs)}")
    dead = [r for r in runs if not r.won and not r.cutoff]
    print("cutoffs", {key: sum(r.cutoff == key for r in runs) for key in ("choices", "rounds")})
    print("deaths by floor", dict(sorted(Counter(r.floor for r in dead).items())))
    print("deaths by enemy", dict(Counter(r.enemy for r in dead).most_common()))
    for boss in sorted({r.boss for r in runs}):
        assigned = [r for r in runs if r.boss == boss]
        reached = [r for r in assigned if r.boss_hp is not None]
        wins = sum(r.won for r in assigned)
        rate = f"{wins / len(reached):.2%}" if reached else "n/a"
        hp = f"{mean(r.boss_hp for r in reached):.2f}" if reached else "n/a"
        print(f"{boss} assigned={len(assigned)} reached={len(reached)} hp={hp} "
              f"clears={wins} win_if_reached={rate} clear_per_seed={wins/len(assigned):.2%}")


def tuning():
    base = Rules()
    yield "base", base
    for name, change in [
        ("heal40", dict(heal_below=.4)), ("heal60", dict(heal_below=.6)),
        ("potion50", dict(potion_below=.5)), ("seek", dict(seek_elites=True)),
        ("events", dict(random_events=True)), ("neow", dict(random_neow=True)),
        ("any_gain", dict(min_score=0)), ("selective", dict(min_score=.05)),
        ("upgrade", dict(first_upgrade=True)), ("buy", dict(buy_any=True)),
    ]:
        yield name, replace(base, **change)
    yield "chosen", CHOSEN


def evaluate(name, seeds, network, rules):
    print(name, rules, flush=True)
    start = time.monotonic()
    runs = play(seeds, lambda sim: Baseline(sim, network, rules))
    elapsed = time.monotonic() - start
    OUTPUT.mkdir(exist_ok=True, parents=True)
    data = dict(network=network, rules=asdict(rules) if rules else None,
                seconds=elapsed, runs=[asdict(r) for r in runs])
    (OUTPUT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    report(runs)
    print(f"seconds={elapsed:.2f} runs/s={len(runs)/elapsed:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--test", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    if args.tune:
        for name, rules in tuning():
            evaluate("tune-" + name, TUNE_SEEDS, True, rules)
    else:
        for fight, network in (("network", True), ("random", False)):
            for other, rules in (("rules", CHOSEN), ("random", None)):
                evaluate(f"test-{fight}-{other}", TEST_SEEDS, network, rules)


if __name__ == "__main__":
    main()
