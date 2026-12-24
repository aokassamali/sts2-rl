"""Train RunNet on one to three acts and measure wins on the tune seeds.

    .venv-sts2/bin/python train_runs.py results/training/runs --hours 6 --device cuda

Ctrl+C saves and stops. Repeat the command to resume. Open progress.html in the
training folder to follow the run.
"""
import argparse
import json
import math
from pathlib import Path
import resource
import signal
from time import perf_counter

import torch

import score_runs
from sts2rl.agents.fight_net import copy_fight_weights
from sts2rl.model import RunNet
from sts2rl.progress import write_page
from sts2rl.run_stats import EliteFights, EvaluationStats
from sts2rl.run_training import decision_bytes, forward, in_fight, learn, play_batch, split_pieces
from sts2rl.sim import RunSim
from train_combat import SLOTS, STEPS, WON, append, tree


def training_seeds(done):
    """Count a seed as soon as RunSim reserves it. A restart skips live and reserved runs."""
    while True:
        number = done["seed"]
        done["seed"] += 1
        yield f"train-{number}"


def rules_rate(seeds, path=score_runs.OUTPUT / "tune-chosen.json"):
    if path.exists():
        runs = {r["seed"]: r for r in json.loads(path.read_text())["runs"] if not r["error"]}
        if all(s in runs for s in seeds):
            return sum(runs[s]["won"] for s in seeds) / len(seeds)


def summary(runs, stats=None, acts=1):
    good = [r for r in runs if not r.error]
    n = len(good)
    result = dict(runs=n, errors=len(runs) - n, stalled=sum(bool(r.cutoff) for r in good),
                  floor=sum(r.floor for r in good) / n if n else None)
    wins = sum(r.won for r in good) / n if n else None
    if acts > 1:
        rows = []
        for act in range(1, acts + 1):
            reached = sum(r.act >= act for r in good)
            boss = sum(r.bosses_beaten >= act or (r.seed, act) in stats.at_boss for r in good)
            beaten = sum(r.bosses_beaten >= act for r in good)
            rows.append(dict(act=act, reached=reached / n if n else None, reached_boss=boss / n if n else None,
                             clear_rate=beaten / n if n else None, **stats.summary(good, act)))
        return dict(**result, win_rate=wins, acts=rows)

    hp = [r.boss_hp for r in good if r.boss_hp is not None]
    bosses = {}
    for boss in sorted({r.boss for r in good}):
        assigned = [r for r in good if r.boss == boss]
        bosses[boss] = dict(assigned=len(assigned), reached=sum(r.boss_hp is not None for r in assigned),
                            wins=sum(r.won for r in assigned))
    return dict(**result, clear_rate=wins, reached=len(hp) / n if n else None,
                boss_hp=sum(hp) / len(hp) if hp else None, bosses=bosses,
                **(stats.summary(good) if stats else {}))


@torch.no_grad()
def evaluate(network, seeds, device, slots, acts=1, ascension=0):
    def make_player(sim):
        nonlocal stats
        stats = EvaluationStats(sim, acts)
        return choose

    def choose(obs, active):
        rows = torch.tensor([i for i, seed in enumerate(active) if seed is not None], dtype=torch.long)
        moves = obs.moves[2].long().argmax(1)
        if len(rows):
            scores, _ = forward(network, tree(lambda x: x[rows], obs), device)
            moves[rows] = scores.argmax(1).cpu()
        stats.record(obs, active, moves, in_fight(obs, stats.kinds))
        return moves

    stats = None
    network.eval()
    try:
        runs = score_runs.play(seeds, make_player, slots=slots, acts=acts, ascension=ascension)
        return summary(runs, stats, acts)
    finally:
        network.train()


def save(path, network, optimizer, vocabs, done, device, elite_bonus=0., acts=1, ascension=0):
    temp = path.with_suffix(".tmp")
    torch.save(dict(network=network.state_dict(), optimizer=optimizer.state_dict(), vocabs=vocabs,
                    done=done, elite_bonus=elite_bonus, acts=acts, ascension=ascension, rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None), temp)
    temp.replace(path)


def upgrade_log(path):
    """Older rows lack elite counts and were all played at ascension zero."""
    if path.exists():
        lines = path.read_text().splitlines()
        columns = {"elites_beaten_per_run": "", "ascension": "0"}
        missing = [key for key in columns if lines and key not in lines[0].split(",")]
        if missing:
            header = lines[0] + "," + ",".join(missing)
            suffix = "," + ",".join(columns[key] for key in missing)
            temp = path.with_suffix(".tmp")
            temp.write_text(header + "\n" + "".join(s + suffix + "\n" for s in lines[1:]))
            temp.replace(path)


def copy_run_weights(network, vocabs, path, ascension=0):
    """Start a new policy from a run checkpoint. Encounter IDs are one-based."""
    source = torch.load(path, map_location="cpu", weights_only=True)
    old = source["vocabs"]
    count = len(old["encounters"])
    if old != (vocabs | {"encounters": vocabs["encounters"][:count]}):
        raise RuntimeError("Starting checkpoint and RunSim vocabularies differ")
    fresh = network.state_dict()
    guesses = ("value.", "outside_value.")
    policy = {k: v for k, v in source["network"].items() if not k.startswith(guesses)}
    value = {k: v for k, v in fresh.items() if k.startswith(guesses)}
    boss = "situation.boss.weight"
    extra = fresh[boss][count + 1:]
    policy[boss] = torch.cat((policy[boss], extra))
    previous = source.get("ascension", 0)
    if previous != ascension:
        # player_features[9] was always zero at A0, leaving its weights random.
        policy["player.project.weight"][:, 9].zero_()
        print(f"Zeroed player ascension column 9 for transfer from A{previous} to A{ascension}.", flush=True)
    network.load_state_dict(policy | value)
    print(f"Copied policy weights from {path} by name, including {count} encounters. "
          f"Fresh: {len(extra)} new encounter rows, value head and optimizer.", flush=True)


def start(sim, saved, device, learning_rate, source=None):
    vocabs = dict(cards=sim.card_vocab, enemies=sim.enemy_vocab, run=sim.run_vocab, encounters=sim.encounters)
    network = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters))
    if saved:
        if vocabs != saved["vocabs"]:
            raise RuntimeError("Checkpoint and RunSim vocabularies differ")
        network.load_state_dict(saved["network"])
        torch.set_rng_state(saved["rng"])
        if device == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"])
    elif source is not None:
        copy_run_weights(network, vocabs, source, sim.ascension)
    else:
        copy_fight_weights(network, sim)
    network.to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
    return network, optimizer, vocabs


def update(network, optimizer, sim, obs, waiting, device, warmup, elites, bosses, acts):
    begin = perf_counter()
    moves, ended, after, obs, forward_time = play_batch(network, sim, obs, device, bosses, waiting, elites)
    if waiting is None:
        print(f"{decision_bytes(moves):,} bytes per decision", flush=True)
    for r in ended:
        if r.error:
            print("simulator error:", r.error, flush=True)
    batch, waiting = split_pieces(moves, ended, after)
    del moves
    played = perf_counter()
    stats = learn(network, optimizer, batch, device, warmup)
    if device == "cuda":
        torch.cuda.synchronize()
    now = perf_counter()
    stats.update(ended=len(ended), wins=sum(r.outcome == WON for r in ended),
                 errors=sum(r.outcome == 4 for r in ended), stalled=sum(r.outcome == 3 for r in ended),
                 waiting=len(waiting.picked), eligible=len(batch.picked),
                 moves_per_second=sim.slots * STEPS / (now - begin),
                 play_seconds=played - begin - forward_time, forward_seconds=forward_time,
                 learn_seconds=now - played, elites_beaten_per_run=elites.finish(ended))
    if acts > 1:
        for act in range(1, acts + 1):
            stats[f"ended_act_{act}"] = sum(r.act == act for r in ended)
    return obs, waiting, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--acts", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--ascension", type=int, choices=range(11), default=0)
    parser.add_argument("--start", type=Path, metavar="CHECKPOINT", help="start a new run from this RunNet policy")
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--eval-minutes", type=float, default=15)
    parser.add_argument("--eval-runs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="falls to 0 by the end of the run")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for the simulator")
    parser.add_argument("--slots", type=int, default=SLOTS)
    parser.add_argument("--warmup-updates", type=int, default=20)
    parser.add_argument("--elite-bonus", type=float, default=0., help="extra reward for each elite fight won")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.slots, args.eval_runs, args.hours, args.eval_minutes) <= 0 or args.warmup_updates < 0:
        parser.error("Expected positive slots, evaluation size and times, and nonnegative warm-up")
    if not math.isfinite(args.elite_bonus):
        parser.error("--elite-bonus must be finite")
    args.folder.mkdir(parents=True, exist_ok=True)
    device = args.device
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    checkpoint = args.folder / "checkpoint.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.exists() else None
    if saved and saved.get("acts", 1) != args.acts:
        parser.error(f"Checkpoint requires --acts {saved.get('acts', 1)}, got {args.acts}")
    if saved and saved.get("ascension", 0) != args.ascension:
        parser.error(f"Checkpoint requires --ascension {saved.get('ascension', 0)}, got {args.ascension}")
    if saved and saved.get("elite_bonus", 0.) != args.elite_bonus:
        parser.error(f"Checkpoint requires --elite-bonus {saved.get('elite_bonus', 0.)}, got {args.elite_bonus}")
    done = saved["done"] if saved else dict(seconds=0., moves=0, runs=0, batches=0, updates=0, pieces=0,
                                           seed=args.seed, last_test=0.)
    seeds = [f"tune-{i}" for i in range(args.eval_runs)]
    settings = dict(acts=args.acts, ascension=args.ascension)
    tune = dict(first=seeds[0], last=seeds[-1], **settings,
                rules=rules_rate(seeds) if args.acts == 1 and args.ascension == 0 else None)
    limit = args.hours * 3600
    started = perf_counter() - done["seconds"]
    stopping = []
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stopping.append(True))

    def show(state):
        done["seconds"] = perf_counter() - started
        try:
            write_page(args.folder, state, done["seconds"], limit, tune=tune)
        except Exception as error:
            print("progress page:", error, flush=True)

    def test(player="network"):
        show("testing")
        result = evaluate(network, seeds, device, args.slots, **settings)
        minutes = 0. if player == "untrained" else done["seconds"] / 60
        row = dict(player=player, ascension=args.ascension, minutes=minutes, moves=done["moves"], **result)
        print("test", json.dumps(row), flush=True)
        with (args.folder / "tests.jsonl").open("a") as file:
            file.write(json.dumps(row) + "\n")
        show("training")
        done["last_test"] = done["seconds"]

    state = "crashed"
    try:
        with RunSim(training_seeds(done), slots=args.slots, threads=args.threads, max_decisions=3000,
                    **settings) as sim:
            network, optimizer, vocabs = start(sim, saved, device, args.learning_rate, args.start)
            bosses = [0] * args.slots
            elites = EliteFights(sim, args.elite_bonus, args.acts)
            upgrade_log(args.folder / "log.csv")
            print(f"{device}, ascension={args.ascension}, {done['moves']} moves, next seed train-{done['seed']}",
                  flush=True)
            show("training")
            next_save = done["seconds"] + 60
            try:
                if not saved and not stopping:
                    test("untrained")
                obs, waiting = sim.reset(), None
                while done["seconds"] < limit and not stopping:
                    for group in optimizer.param_groups:
                        group["lr"] = args.learning_rate * (1 - done["seconds"] / limit)
                    warmup = done["updates"] < args.warmup_updates
                    obs, waiting, stats = update(network, optimizer, sim, obs, waiting, device, warmup,
                                                 elites, bosses, args.acts)
                    done["seconds"] = perf_counter() - started
                    done["moves"] += args.slots * STEPS
                    done["runs"] += stats["ended"]
                    done["batches"] += 1
                    done["updates"] += int(stats["steps"] > 0)
                    done["pieces"] += stats["pieces"]
                    row = dict(minutes=done["seconds"] / 60, moves=done["moves"], runs=done["runs"],
                               next_seed=done["seed"], warmup=int(warmup), **stats, ascension=args.ascension)
                    append(args.folder / "log.csv", row)
                    if done["seconds"] >= next_save:
                        print(json.dumps({k: round(v, 3) for k, v in row.items() if v is not None}), flush=True)
                        save(checkpoint, network, optimizer, vocabs, done, device, args.elite_bonus, **settings)
                        show("training")
                        next_save = done["seconds"] + 60
                    if not stopping and done["seconds"] - done["last_test"] >= args.eval_minutes * 60:
                        test()
                if not stopping and done["last_test"] < done["seconds"]:
                    test()
            except RuntimeError as error:
                # A terminal Ctrl+C can also stop the child simulator mid-step.
                if not stopping or not str(error).startswith("Sts2Bench exited"):
                    raise
            done["seconds"] = perf_counter() - started
            save(checkpoint, network, optimizer, vocabs, done, device, args.elite_bonus, **settings)
        state = "stopped" if stopping else "finished"
    finally:
        show(state)
        peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"{state}, peak GPU memory {peak / 2**20:.1f} MiB, trainer peak RSS {rss / 1024:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
