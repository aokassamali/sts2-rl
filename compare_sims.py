"""Record Ironclad A0 fights in sts2-cli and compare every decision with sts2-sim."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import time

from sts2rl.agents.random_agent import legal_combat_moves
from sts2rl.client import CLI, ENGINE, open_engine


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/accuracy"
BENCH = ROOT / "sim/Sts2Bench/bin/Release/net9.0/Sts2Bench.dll"
ENCOUNTERS = (
    "SHRINKER_BEETLE_WEAK", "SLIMES_NORMAL", "RUBY_RAIDERS_NORMAL",
    "SLITHERING_STRANGLER_NORMAL", "CORPSE_SLUGS_NORMAL", "TWO_TAILED_RATS_NORMAL",
    "BYRDONIS_ELITE", "PHANTASMAL_GARDENERS_ELITE", "VANTOM_BOSS", "LAGAVULIN_MATRIARCH_BOSS",
)
FORMAT_VERSION = 1
MAX_DECISIONS = 500


def fingerprint():
    return {
        "version": FORMAT_VERSION,
        "engine_sha256": hashlib.sha256(ENGINE.read_bytes()).hexdigest(),
        "godot_sha256": hashlib.sha256(ENGINE.with_name("GodotSharp.dll").read_bytes()).hexdigest(),
        "sts2_sha256": hashlib.sha256((CLI / "lib/sts2.dll").read_bytes()).hexdigest(),
    }


def power_names():
    # Match LocLookup.Power and StripBBCode in sts2-cli's RunSimulator.cs.
    data = json.loads((CLI / "localization_eng/powers.json").read_text(encoding="utf-8"))
    return {key.removesuffix(".title"): re.sub(r"\[/?[a-zA-Z_][a-zA-Z0-9_=]*\]", "", title)
            for key, title in data.items() if key.endswith(".title")}


def fields(item, *keys):
    return {key: item[key] for key in keys}


def real_state(state):
    enemies = []
    for enemy in state["enemies"]:
        intents = [{"type": i["type"], "damage": i.get("damage"), "hits": i.get("hits")}
                   for i in enemy["intents"] or []]
        powers = [fields(p, "id", "amount") for p in enemy["powers"] or []]
        enemies.append(dict(fields(enemy, "id", "hp", "max_hp", "block"),
                            intents=intents, powers=powers))
    player = fields(state["player"], "hp", "max_hp", "block")
    player["powers"] = [fields(p, "name", "amount") for p in state["player_powers"] or []]
    return {
        "round": state["round"],
        "energy": state["energy"],
        "max_energy": state["max_energy"],
        "hand": [fields(c, "id", "upgraded", "cost", "can_play", "target_type")
                 for c in state["hand"]],
        "enemies": enemies,
        "player": player,
        "draw_pile_count": state["draw_pile_count"],
        "discard_pile_count": state["discard_pile_count"],
    }


def record(encounter, seed, hp):
    seed = str(seed)
    rng = random.Random(f"{encounter}:{seed}")
    moves, states = [], []
    fight = dict(encounter=encounter, seed=seed, hp=hp, moves=moves, states=states, result=None)
    decision = 1
    try:
        with open_engine() as send:
            start = send({"cmd": "start_run", "character": "Ironclad", "ascension": 0,
                          "seed": seed, "lang": "en"})
            if start["decision"] not in ("event_choice", "map_select"):
                raise ValueError(f"Unexpected opening decision {start['decision']}")
            setup = send({"cmd": "set_player", "hp": hp, "max_hp": hp})
            if setup["player"]["hp"] != hp or setup["player"]["max_hp"] != hp:
                raise ValueError(f"Could not set player HP to {hp}")
            state = send({"cmd": "enter_room", "type": "combat", "encounter": encounter})
            while state["decision"] == "combat_play":
                if len(moves) == MAX_DECISIONS:
                    raise RuntimeError(f"Fight still in progress at the {MAX_DECISIONS} decision cap")
                states.append(real_state(state))
                move = rng.choice(legal_combat_moves(state))
                moves.append(move)
                state = send(move)
                decision += 1

            end = state["decision"]
            if not states or end not in ("game_over", "card_reward", "map_select"):
                raise ValueError(f"Unexpected decision {end}")
            won = state["victory"] if end == "game_over" else True
            # The terminal CLI prompt has HP after combat, but no round counter.
            fight["result"] = dict(won=won, hp=state["player"]["hp"], turns=states[-1]["round"])
    except Exception as exc:
        fight.update(error=f"{type(exc).__name__}: {exc}", error_decision=decision)
    return fight


def load_or_record(directory, encounter, seed, version, rerecord):
    path = directory / f"{encounter}_{seed}.json"
    hp = 999 if 10 <= seed <= 19 else 80
    if path.is_file() and not rerecord:
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (isinstance(saved, dict) and saved.get("fingerprint") == version
                    and saved["encounter"] == encounter and saved["seed"] == str(seed)
                    and saved["hp"] == hp and "result" in saved and not saved.get("error")
                    and isinstance(saved["states"], list) and isinstance(saved["moves"], list)):
                return saved, True
        except (KeyError, ValueError):
            pass  # Replace a damaged recording.

    fight = record(encounter, seed, hp)
    fight["fingerprint"] = version
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(fight) + "\n", encoding="utf-8")
    temp.replace(path)
    return fight, False


def replay(fights, directory):
    dotnet = shutil.which("dotnet") or str(Path.home() / ".dotnet/dotnet")
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, suffix=".jsonl") as batch:
        for fight in fights:
            command = fields(fight, "encounter", "seed", "hp", "moves")
            batch.write(json.dumps(command) + "\n")
        batch.flush()
        run = subprocess.run([dotnet, str(BENCH), "--replay", batch.name],
                             text=True, capture_output=True, timeout=120)
    if run.returncode:
        raise RuntimeError(f"Sts2Bench exited {run.returncode}: {run.stderr.strip()}")
    lines = run.stdout.splitlines()
    if len(lines) != len(fights):
        raise RuntimeError(f"Expected {len(fights)} replays, received {len(lines)}")
    for fight, line in zip(fights, lines):
        try:
            sim = json.loads(line)
            if sim["encounter"] != fight["encounter"] or sim["seed"] != fight["seed"]:
                raise ValueError(sim.get("error") or "Wrong encounter or seed in replay")
            if not isinstance(sim["states"], list) or "result" not in sim:
                raise ValueError("Missing states or result")
            yield sim
        except (KeyError, ValueError, TypeError) as exc:
            yield dict(states=[], result=None, error=f"Invalid replay: {exc}")


def sim_state(state, names):
    player = state.get("player") or {}
    if not player.get("powers"):
        return state
    powers = []
    for power in player["powers"]:
        power = power.copy()
        key = power.pop("id", "<missing>")
        # Never let the CLI's fallback (the literal key) match a missing title.
        power["name"] = names.get(key, f"<unmapped {key}.title>")
        powers.append(power)
    return dict(state, player=dict(player, powers=powers))


def power_key(power):
    return power.get("id", power.get("name", "")), power.get("amount", 0)


def first_difference(real, sim, field=""):
    if type(real) is not type(sim):
        return field, real, sim
    if isinstance(real, dict):
        for key in real | sim:
            path = f"{field}.{key}" if field else key
            if key not in real or key not in sim:
                return path, real.get(key, "<missing>"), sim.get(key, "<missing>")
            diff = first_difference(real[key], sim[key], path)
            if diff:
                return diff
    elif isinstance(real, list):
        if len(real) != len(sim):
            return f"{field}.length", len(real), len(sim)
        if field.endswith(".powers"):
            real, sim = sorted(real, key=power_key), sorted(sim, key=power_key)
        for index, (a, b) in enumerate(zip(real, sim)):
            diff = first_difference(a, b, f"{field}[{index}]")
            if diff:
                return diff
    elif real != sim:
        return field, real, sim
    return None


@dataclass
class Mismatch:
    decision: int
    field: str
    real: object
    sim: object


def compare_fight(real, sim, names):
    """Count compared states and return the first difference. Decision 1 is the opening hand."""
    compared = 0
    for compared, (a, b) in enumerate(zip(real["states"], sim["states"]), start=1):
        diff = first_difference(a, sim_state(b, names))
        if diff:
            return compared, Mismatch(compared, *diff)

    errors = [run.get("error_decision") or max(1, compared)
              for run in (real, sim) if run.get("error")]
    counts = len(real["states"]), len(sim["states"])
    # A rejected move explains a short replay. An error later in the other
    # fight must not obscure an earlier decision count difference.
    if counts[0] != counts[1] and (not errors or min(errors) > compared + 1):
        return compared, Mismatch(compared + 1, "decisions", *counts)
    if errors:
        return compared, Mismatch(min(errors), "error", real.get("error"), sim.get("error"))
    if len(real["moves"]) != compared:
        return compared, Mismatch(compared + 1, "moves", len(real["moves"]), compared)
    if not real["result"] or not sim["result"]:
        return compared, Mismatch(compared + 1, "result", real["result"], sim["result"])
    diff = first_difference(real["result"], sim["result"], "result")
    return compared, Mismatch(compared + 1, *diff) if diff else None


def enemy_name(fight, mismatch):
    if mismatch.decision <= len(fight["states"]):
        enemies = fight["states"][mismatch.decision - 1].get("enemies", [])
        match = re.match(r"enemies\[(\d+)\]", mismatch.field)
        if match:
            return enemies[int(match[1])].get("id", fight["encounter"])
        if len({enemy.get("id") for enemy in enemies}) == 1:
            return enemies[0].get("id", fight["encounter"])
    return fight["encounter"]


def cli_error(error):
    # The client includes the entire deck and stack trace. Keep those in the recording.
    code = re.search(r"'error_code': '([^']+)'", error or "")
    if code:
        return code[1]
    return error.splitlines()[0] if error else None


def describe(fight, sim, mismatch):
    # For a rejected move, include the attempted move. A state precedes its move.
    completed = mismatch.decision - 1
    if mismatch.field == "error" and mismatch.decision <= len(sim["states"]):
        completed += 1
    moves = fight["moves"][:completed]
    last = moves[-1] if moves else None
    real = cli_error(mismatch.real) if mismatch.field == "error" else mismatch.real
    line = (f"{fight['encounter']} seed={fight['seed']} decision={mismatch.decision} "
            f"last_move={json.dumps(last)} field={mismatch.field} "
            f"real={json.dumps(real)} sim={json.dumps(mismatch.sim)}")
    card = re.match(r"hand\[(\d+)\]", mismatch.field)
    if card:
        hand = fight["states"][mismatch.decision - 1]["hand"]
        line += f" card={hand[int(card[1])].get('id', '<missing>')}"
    # A later failure must still be visible when a state already differed.
    if mismatch.field != "error":
        for label, run in (("real", fight), ("sim", sim)):
            if run.get("error"):
                error = cli_error(run["error"]) if label == "real" else run["error"]
                at = run.get("error_decision") or max(1, len(run["states"]))
                line += f" {label}_error_at_{at}={json.dumps(error)}"
            elif run["result"] is None:
                line += f" {label}_unfinished"
    return line


def report(fights, replays, names):
    totals, decisions = Counter(), Counter()
    failures = defaultdict(Counter)
    by_field, by_enemy = Counter(), Counter()
    details = []
    errors = unfinished = 0
    for fight, sim in zip(fights, replays, strict=True):
        encounter = fight["encounter"]
        totals[encounter] += 1
        count, mismatch = compare_fight(fight, sim, names)
        decisions[encounter] += count
        if fight.get("error") or sim.get("error"):
            errors += 1
        if fight["result"] is None or sim["result"] is None:
            unfinished += 1
        if mismatch:
            field = re.sub(r"\[\d+\]", "[]", mismatch.field)
            failures[encounter][field] += 1
            details.append(describe(fight, sim, mismatch))
            by_field[field] += 1
            by_enemy[enemy_name(fight, mismatch)] += 1

    lines = [f"{'Encounter':<29} {'Matched':>8} {'Decisions':>10}  First mismatches"]
    for encounter, total in totals.items():
        matched = total - sum(failures[encounter].values())
        summary = ", ".join(f"{field}={n}" for field, n in failures[encounter].most_common())
        lines.append(f"{encounter:<29} {matched:>4}/{total:<3} "
                     f"{decisions[encounter]:>10}  {summary or '0'}")
    lines.append(f"{'Total':<29} {len(fights) - len(details):>4}/{len(fights):<3} "
                 f"{sum(decisions.values()):>10}  {len(details)}")
    lines.append(f"Fights with errors={errors} unfinished={unfinished}")
    if details:
        lines.extend(["", "First mismatch per fight (decisions start at 1, result follows last move)",
                      *details, "", "By field"])
        lines.extend(f"{field} {n}" for field, n in by_field.most_common())
        lines.append("By enemy (encounter if ambiguous)")
        lines.extend(f"{enemy} {n}" for enemy, n in by_enemy.most_common())
    return "\n".join(lines), bool(details)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounters", nargs="+", default=ENCOUNTERS, help="Act 1 encounter IDs")
    parser.add_argument("--seeds", nargs="+", default=["20"],
                        help="Number of seeds from 0 (default 20), or a list such as 0,10")
    parser.add_argument("--rerecord", action="store_true", help="Replace existing recordings")
    args = parser.parse_args()
    encounters = ",".join(args.encounters).split(",")
    if any(not re.fullmatch(r"[A-Z0-9_]+", name) for name in encounters):
        parser.error("Invalid encounter ID")
    try:
        seeds = [int(s) for s in ",".join(args.seeds).split(",")]
    except ValueError:
        parser.error("--seeds expects a positive count or a list of seeds")
    if min(seeds) < 0 or seeds == [0]:
        parser.error("Use a positive count or nonnegative seeds")
    if len(seeds) == 1:
        seeds = range(seeds[0])
    return encounters, seeds, args.rerecord


def main():
    # The engine, its reader thread and the replay process inherit this affinity.
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    encounters, seeds, rerecord = arguments()
    start = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    version, names = fingerprint(), power_names()
    total = len(encounters) * len(seeds)
    fights = []
    reused = 0
    print(f"Checking {total} Ironclad A0 fights...", flush=True)
    for encounter in encounters:
        for seed in seeds:
            fight, cached = load_or_record(RESULTS, encounter, seed, version, rerecord)
            reused += cached
            fights.append(fight)
            if len(fights) % 10 == 0 or len(fights) == total:
                print(f"{len(fights)}/{total} fights ready, recorded={len(fights) - reused} "
                      f"reused={reused} elapsed={time.perf_counter() - start:.1f}s", flush=True)

    print("Replaying in sts2-sim...", flush=True)
    try:
        output, failed = report(fights, replay(fights, RESULTS), names)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        error = dict(states=[], result=None, error=str(exc))
        output, failed = report(fights, [error] * len(fights), names)
    output += f"\nElapsed {time.perf_counter() - start:.2f}s"
    print(output)
    path = RESULTS / "report.txt"
    path.write_text(output + "\n", encoding="utf-8")
    print(f"Saved {path}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
