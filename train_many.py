"""Train RunNet with one learner and several collectors. Repeat the command to resume."""
import argparse
import json
import math
import multiprocessing
import os
from pathlib import Path
from queue import Empty
import shutil
import signal
from tempfile import TemporaryDirectory
from threading import Thread, main_thread
from time import perf_counter

import torch

from sts2rl.collect import atomic_save, collect, random_state, unpack
from sts2rl.model import RunNet
from sts2rl.progress import write_page
from sts2rl.run_training import Batch, Groups, decision_bytes, learn, move_positions
from sts2rl.sim import RunSim
from train_combat import append, tree
from train_runs import evaluate, start


def merge(blocks):
    """Join trimmed observations at the widest used size on each axis."""
    def join(*tensors):
        shapes = [t.shape[1:] for t in tensors]
        if all(s == shapes[0] for s in shapes):
            return torch.cat(tensors)
        shape = tuple(map(max, zip(*shapes)))
        result = tensors[0].new_zeros((sum(map(len, tensors)), *shape))
        start = 0
        for t in tensors:
            result[start:start + len(t), *(slice(n) for n in t.shape[1:])] = t
            start += len(t)
        return result

    store = tree(join, *blocks)
    start = 0
    for block in blocks:
        end = start + len(block.source)
        moves = tuple(t[start:end] for t in store.moves)
        pos, target, _ = move_positions(moves, block, store)
        moves[0].copy_(pos)
        moves[1].copy_(target)
        start = end
    return store


class Update:
    """Keep decisions in collection order, with one observation store per kind."""

    def __init__(self, parts):
        self.data_seconds = 0.
        batches = []
        offset = 0
        for batch, keep in parts:
            part = batch if len(keep) == len(batch.picked) else batch.rows(keep)
            batches.append(part._replace(piece=part.piece + offset))
            offset += int(batch.piece.max()) + 1
        columns = {key: torch.cat([getattr(b, key) for b in batches]) for key in Batch._fields[1:]}
        if isinstance(batches[0].obs, Groups):
            blocks = {}
            for batch in batches:
                for kind, obs in batch.obs.blocks.items():
                    blocks.setdefault(kind, []).append(obs)
            stores = {kind: merge(group) for kind, group in blocks.items()}
            obs = Groups.from_blocks(stores, columns["fight"])
        else:
            obs = tree(lambda *ts: torch.cat(ts), *(b.obs for b in batches))
        self.batch = Batch(obs, **columns)
        self.credits, self.fight = self.batch.credits, self.batch.fight
        self.bytes_per_decision = decision_bytes(self.batch)

    def rows(self, indices):
        start = perf_counter()
        result = self.batch.rows(indices)
        self.data_seconds += perf_counter() - start
        return result


def take_batches(get, target, version, waiting):
    """Take whole rounds until at least target decisions remain after the age cut."""
    parts, ages = [], []
    counts = dict(batches=0, eligible=0, dropped=0, data_seconds=0.)
    while counts["eligible"] < target:
        item = get()
        if item is None:
            return
        start = perf_counter()
        index, finished, stats = item
        waiting[index] = stats["waiting"]
        for key, value in stats.items():
            if key != "waiting":
                counts[key] = counts.get(key, 0) + value
        counts["batches"] += 1
        age = version - finished.versions
        keep = (age <= 6).nonzero().flatten()
        counts["dropped"] += len(age) - len(keep)
        counts["eligible"] += len(keep)
        if len(keep):
            parts.append((finished.batch, keep))
            ages.append(age[keep])
        counts["data_seconds"] += perf_counter() - start
    start = perf_counter()
    counts["waiting"] = sum(waiting)
    good = counts["ended"] - counts["errors"]
    beaten = counts.pop("elites_beaten")
    counts["elites_beaten_per_run"] = beaten / good if good else None
    data, ages = Update(parts), torch.cat(ages)
    data.data_seconds = counts.pop("data_seconds") + (perf_counter() - start)
    return data, ages, counts


def update_average(average, weights):
    for key, value in weights.items():
        if value.is_floating_point():
            average[key].mul_(.99).add_(value, alpha=.01)


def train(network, optimizer, data, ages, warmup, args):
    begin = perf_counter()
    learned = []
    stats = learn(network, optimizer, data, args.device, warmup, args.minibatch, learned)
    if args.device == "cuda":
        torch.cuda.synchronize()
    age = ages[torch.cat(learned)] if learned else None
    stats.update(mean_age=age.float().mean().item() if learned else None,
                 max_age=int(age.max()) if learned else None, learn_seconds=perf_counter() - begin,
                 bytes_per_decision=data.bytes_per_decision, data_seconds=data.data_seconds)
    return stats


def upgrade_log(path):
    """Leave the two measurements blank for updates made before compact storage."""
    if path.exists():
        lines = path.read_text().splitlines()
        if lines and "bytes_per_decision" not in lines[0].split(","):
            temp = path.with_suffix(".tmp")
            temp.write_text(lines[0] + ",bytes_per_decision,data_seconds\n" +
                            "".join(line + ",,\n" for line in lines[1:]))
            temp.replace(path)


def log_update(args, done, counts, stats, warmup, version, seconds, duration, next_seed):
    moves = counts.pop("moves")
    wait_seconds = counts.pop("wait_seconds")
    data_seconds = stats.pop("data_seconds")
    size = stats.pop("bytes_per_decision")
    done["moves"] += moves
    done["batches"] += counts.pop("batches")
    done["runs"] += counts["ended"]
    done["updates"] += int(stats["steps"] > 0)
    done["pieces"] += stats["pieces"]
    row = dict(minutes=seconds / 60, moves=done["moves"], runs=done["runs"], next_seed=next_seed,
               warmup=int(warmup), **stats, **counts, moves_per_second=moves / duration,
               ascension=args.ascension, collectors=args.collectors, version=version,
               wait_seconds=wait_seconds, learning_rate=str(args.learning_rate),
               bytes_per_decision=size, data_seconds=data_seconds)
    append(args.folder / "log.csv", row)
    return row


def save(args, network, optimizer, vocabs, done, average, version, folder):
    rng = {int(p.stem.split("-")[1]): torch.load(p, weights_only=True) for p in folder.glob("rng-*.pt")}
    checkpoint = dict(network=network.state_dict(), optimizer=optimizer.state_dict(), vocabs=vocabs,
                      done=done, elite_bonus=args.elite_bonus, acts=args.acts, ascension=args.ascension,
                      **random_state(args.device), average=average, version=version, collector_rng=rng)
    path = args.folder / "checkpoint.pt"
    atomic_save(checkpoint, path)
    hour = int(done["seconds"] // 3600)
    if hour:
        copy = args.folder / f"checkpoint-{hour:03}h.pt"
        if not copy.exists():
            temp = copy.with_suffix(".tmp")
            shutil.copyfile(path, temp)
            temp.replace(copy)


def tester(args, folder, vocabs, pipe):
    seeds = [f"tune-{i}" for i in range(args.eval_runs)]
    net = RunNet(vocabs["cards"], vocabs["enemies"], vocabs["run"], len(vocabs["encounters"])).to(args.device)
    while True:
        try:
            player, seconds, moves = pipe.recv()
        except EOFError:
            return
        weights = torch.load(folder / "test.pt", map_location="cpu", weights_only=True)
        lines = []
        for name, state in zip((player, "average"), weights):
            net.load_state_dict(state)
            result = evaluate(net, seeds, args.device, args.slots, args.acts, args.ascension)
            row = dict(player=name, ascension=args.ascension, minutes=seconds / 60, moves=moves, **result)
            lines.append(json.dumps(row))
        with (args.folder / "tests.jsonl").open("a") as file:
            file.write("\n".join(lines) + "\n")
        for line in lines:
            print("test", line, flush=True)
        pipe.send(seconds)


def worker(target, args, folder, *rest):
    """Unwind RunSim on shutdown, even if the learner dies during a blocking call."""
    parent = multiprocessing.parent_process()

    def stop(*_):
        raise SystemExit

    def watch_parent():
        parent.join()
        signal.pthread_kill(main_thread().ident, signal.SIGTERM)

    os.setsid()
    signal.signal(signal.SIGTERM, stop)
    try:
        Thread(target=watch_parent, daemon=True).start()
        torch.set_num_threads(1)
        target(args, folder, *rest)
    finally:
        if not parent.is_alive():
            shutil.rmtree(folder, ignore_errors=True)


def close(processes):
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(4)
        # A killed worker may not have reached RunSim.close().
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if process.is_alive():
            process.kill()
            process.join()
    processes.clear()


class Workers:
    def __init__(self, args, folder, done):
        self.args = args
        self.folder = folder
        self.done = done
        self.ctx = multiprocessing.get_context("spawn")
        self.counter = self.ctx.Value("q", done["seed"])
        self.published = self.ctx.RawValue("q", -1)
        self.queue = self.ctx.Queue(maxsize=args.collectors)
        self.pipe, self.child = self.ctx.Pipe()
        self.collectors, self.testers = [], []
        self.busy = False

    def start(self, vocabs):
        args = (tester, self.args, self.folder, vocabs, self.child)
        process = self.ctx.Process(name="tester", target=worker, args=args)
        process.start()
        self.testers.append(process)
        self.child.close()
        for index in range(self.args.collectors):
            args = (collect, self.args, self.folder, index, self.counter, self.published, self.queue)
            process = self.ctx.Process(name=f"collector-{index}", target=worker, args=args)
            process.start()
            self.collectors.append(process)

    def check(self):
        for process in self.collectors + self.testers:
            if process.exitcode is not None:
                raise RuntimeError(f"{process.name} exited unexpectedly with code {process.exitcode}")

    @property
    def next_seed(self):
        # Only collectors increment the counter. A dead collector can leave the lock held.
        return self.counter.get_obj().value

    def publish(self, network, version):
        atomic_save((version, network.state_dict()), self.folder / "weights.pt")
        self.published.value = version

    def test(self, network, average, player="network"):
        atomic_save((network.state_dict(), average), self.folder / "test.pt")
        try:
            self.pipe.send((player, self.done["seconds"], self.done["moves"]))
        except BrokenPipeError:
            raise RuntimeError("tester exited before evaluation") from None
        self.busy = True

    def tested(self, timeout=0.):
        self.check()
        if self.busy and self.pipe.poll(timeout):
            try:
                self.done["last_test"] = self.pipe.recv()
            except EOFError:
                raise RuntimeError("tester exited during evaluation") from None
            self.busy = False
            return True
        return False

    def wait_for_test(self, stopping):
        while self.busy and not stopping:
            self.tested(.2)

    def close(self):
        close(self.collectors)
        close(self.testers)
        self.pipe.close()
        self.child.close()
        self.queue.close()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--scratch", type=Path, metavar="DIR", help="parent folder for temporary batch files")
    parser.add_argument("--acts", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--ascension", type=int, choices=range(11), default=10)
    parser.add_argument("--collectors", type=int, default=4)
    parser.add_argument("--slots", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--update", type=int, default=65536)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--hours", type=float, default=12)
    parser.add_argument("--eval-minutes", type=float, default=30)
    parser.add_argument("--eval-runs", type=int, default=200)
    parser.add_argument("--start", type=Path, metavar="CHECKPOINT")
    parser.add_argument("--elite-bonus", type=float, default=0.)
    parser.add_argument("--warmup-updates", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    args = parser.parse_args()
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ("collectors", "slots", "threads", "update", "minibatch", "learning_rate",
                 "hours", "eval_minutes", "eval_runs"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.warmup_updates < 0 or not math.isfinite(args.elite_bonus):
        parser.error("Expected nonnegative warm-up and finite elite bonus")
    args.folder.mkdir(parents=True, exist_ok=True)
    path = args.folder / "checkpoint.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None
    if saved:
        for name, default in (("acts", 1), ("ascension", 0), ("elite_bonus", 0.)):
            if saved.get(name, default) != getattr(args, name):
                parser.error(f"Checkpoint requires --{name.replace('_', '-')} {saved.get(name, default)}")
    return args, saved


def run(args, saved, folder, stopping):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    done = saved["done"] if saved else dict(seconds=0., moves=0, runs=0, batches=0, updates=0, pieces=0,
                                           seed=args.seed, last_test=0.)
    settings = dict(acts=args.acts, ascension=args.ascension)
    with RunSim([], slots=1, **settings) as sim:
        network, optimizer, vocabs = start(sim, saved, args.device, args.learning_rate, args.start)
    for group in optimizer.param_groups:
        group["lr"] = args.learning_rate
    weights = saved["average"] if saved and "average" in saved else network.state_dict()
    average = {key: t.to(args.device, copy=True) for key, t in weights.items()}
    version = saved.get("version", done["updates"]) if saved else 0
    if saved:
        upgrade_log(args.folder / "log.csv")
        for index, rng in saved.get("collector_rng", {}).items():
            atomic_save(rng, folder / f"rng-{index}.pt")
    print(f"{args.device}, ascension={args.ascension}, {done['moves']} moves, next seed train-{done['seed']}, "
          f"version={version}, scratch={folder}", flush=True)
    tune = dict(first="tune-0", last=f"tune-{args.eval_runs - 1}", rules=None, **settings)
    limit = args.hours * 3600
    interval = args.eval_minutes * 60
    next_test = done["last_test"] + interval
    next_save = done["seconds"] + 60
    waiting = [0] * args.collectors
    workers = Workers(args, folder, done)
    started = perf_counter() - done["seconds"]

    def show(state):
        try:
            write_page(args.folder, state, done["seconds"], limit, tune=tune)
        except Exception as error:
            print("progress page:", error, flush=True)

    def checkpoint():
        done["seed"] = workers.next_seed
        save(args, network, optimizer, vocabs, done, average, version, folder)

    def tick():
        nonlocal next_save, next_test
        previous = done["seconds"]
        done["seconds"] = perf_counter() - started
        tested = workers.tested()
        if stopping or done["seconds"] >= limit:
            return False
        if done["seconds"] >= next_save or done["seconds"] // 3600 > previous // 3600:
            checkpoint()
            next_save = done["seconds"] + 60
            show("training")
        elif tested:
            show("training")
        if done["seconds"] >= next_test:
            if workers.busy:
                print("Skipping test, previous test still running.", flush=True)
            else:
                workers.test(network, average)
            next_test = done["seconds"] + interval
        return True

    def get():
        while tick():
            try:
                index, path, counts = workers.queue.get(timeout=.2)
                start = perf_counter()
                finished = unpack(path)
                counts["data_seconds"] = perf_counter() - start
                return index, finished, counts
            except Empty:
                pass

    state = "crashed"
    try:
        if done["seconds"] < limit or done["last_test"] < done["seconds"]:
            workers.publish(network, version)
            workers.start(vocabs)
        show("training")
        if not saved and not stopping:
            workers.test(network, average, "untrained")
        while not stopping and done["seconds"] < limit:
            begin = perf_counter()
            result = take_batches(get, args.update, version, waiting)
            if result is None or stopping:
                break
            data, ages, counts = result
            counts["wait_seconds"] = perf_counter() - begin
            warmup = done["updates"] < args.warmup_updates
            stats = train(network, optimizer, data, ages, warmup, args)
            del data, result
            version += 1
            workers.publish(network, version)
            update_average(average, network.state_dict())
            now = perf_counter()
            row = log_update(args, done, counts, stats, warmup, version, now - started, now - begin, workers.next_seed)
            if now - started >= next_save:
                print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
            if not tick():
                break
        close(workers.collectors)
        if not stopping:
            show("testing")
            workers.wait_for_test(stopping)
            if not stopping and done["last_test"] < done["seconds"]:
                workers.test(network, average)
                workers.wait_for_test(stopping)
        state = "stopped" if stopping else "finished"
    finally:
        workers.close()
        if state != "crashed":
            checkpoint()
        show(state)
        print(f"{state}, {done['moves']} moves, next seed train-{done['seed']}, version={version}", flush=True)


def main():
    args, saved = arguments()
    stopping = []
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stopping.append(True))
    scratch = args.scratch
    if scratch is not None:
        scratch.mkdir(parents=True, exist_ok=True)
    elif Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK | os.X_OK):
        scratch = Path("/dev/shm")
    with TemporaryDirectory(prefix="train-many-", dir=scratch) as folder:
        run(args, saved, Path(folder), stopping)


if __name__ == "__main__":
    main()
