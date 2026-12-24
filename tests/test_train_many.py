"""Learner updates, checkpoints and a short stop and resume with Sts2Bench."""
import csv
import io
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from time import perf_counter, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import train_many
from sts2rl.agents.fight_net import CHECKPOINT
from sts2rl.collect import Finished, collect, random_state, training_seeds
from sts2rl.progress import write_page
from sts2rl.run_training import Batch
from sts2rl.sim import BENCH
from tests.test_train_runs import Script, Table
from train_combat import append, tree


def sample(versions, index=0):
    n = len(versions)
    obs = Script("FFF", [1] * 3, [0.] * 3, {}).obs
    obs = tree(lambda t: t[:n], obs)
    batch = Batch(obs, torch.zeros(n, dtype=torch.long), torch.full((n,), .5),
                  torch.ones(n, dtype=torch.bool), torch.arange(n) // 2, torch.arange(n).float(), torch.ones(n))
    counts = dict(moves=256, ended=2, errors=0, waiting=n, elites_beaten=1)
    return index, Finished(batch, torch.tensor(versions)), counts


class LearnerTests(unittest.TestCase):
    def test_resume_adds_measurements_to_old_log_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.csv"
            append(path, dict(moves=120, learning_rate="0.0001"))
            train_many.upgrade_log(path)
            train_many.upgrade_log(path)
            measurements = dict.fromkeys((*train_many.PRACTICE_COLUMNS, *train_many.BOSS_COLUMNS), 0)
            measurements.update(restarts_ended_act2_boss=4, restarts_won_act2_boss=1,
                                decisions_act_1=39, decisions_act_2=78, decisions_act_3=13,
                                first_final_kills=2, boss_deaths_3=3, boss_share_3=.5)
            append(path, dict(moves=250, learning_rate="0.0001", bytes_per_decision=3210,
                              data_seconds=.01, **measurements))
            with path.open() as file:
                first, second = csv.DictReader(file)
            self.assertEqual((first["bytes_per_decision"], first["data_seconds"]), ("", ""))
            self.assertEqual((second["bytes_per_decision"], second["data_seconds"]), ("3210", "0.0100"))
            self.assertEqual(first["decisions_act_1"], "")
            self.assertEqual(first["boss_share_3"], "")
            self.assertEqual(second["boss_deaths_3"], "3")
            self.assertEqual(second["restarts_won_act2_boss"], "1")
            self.assertEqual(len(second), 4 + len(measurements))
            measurements.update(first_final_kills=1, boss_deaths_3=1, boss_share_3=0., restarts_ended_act2_boss=0,
                                restarts_won_act2_boss=0)
            append(path, dict(moves=360, learning_rate="0.0001", bytes_per_decision=3210,
                              data_seconds=.01, **measurements))
            write_page(path.parent, "training", 1, 10, tune={"acts": 3, "ascension": 10})
            page = (path.parent / "progress.html").read_text()
            data = json.loads(page.split("const D = ")[1].split(";\n")[0])
            self.assertEqual(data["practice"]["acts"], [.3, .6, .1])
            self.assertEqual(data["practice"]["restarts"][2], dict(kind="act2_boss", tries=4, wins=1))
            self.assertEqual(data["bosses"]["first_final_kills"], 3)
            self.assertEqual(data["bosses"]["losses"][2], dict(name="First final", deaths=4, share=.375))
            self.assertIsNone(data["bosses"]["losses"][3]["share"])

    def test_boss_shares_weighted_by_death_count_across_collectors(self):
        a, b = sample([0]), sample([0], 1)
        a[2].update(boss_deaths_3=1, boss_share_sum_3=.75, first_final_kills=1)
        b[2].update(boss_deaths_3=2, boss_share_sum_3=.5, first_final_kills=0)
        stream = iter([a, b])
        _, _, counts = train_many.take_batches(lambda: next(stream), 2, 0, [0, 0])
        self.assertEqual((counts["boss_deaths_3"], counts["first_final_kills"]), (3, 1))
        self.assertAlmostEqual(counts["boss_share_3"], 1.25 / 3)
        self.assertIsNone(counts["boss_share_4"])
        self.assertNotIn("boss_share_sum_3", counts)

    def test_pool_sizes_are_latest_per_collector_even_across_updates(self):
        waiting, pools = [0, 0], [{}, {}]

        def send(i, size):
            item = sample([0], i)
            item[2].update(pool_act1_boss=size, deaths_act1_boss=1)
            return item

        stream = iter([send(0, 7), send(1, 2), send(0, 10), send(1, 6)])
        _, _, counts = train_many.take_batches(lambda: next(stream), 3, 0, waiting, pools)
        self.assertEqual((counts["pool_act1_boss"], counts["deaths_act1_boss"]), (12, 3))
        _, _, counts = train_many.take_batches(lambda: next(stream), 1, 0, waiting, pools)
        self.assertEqual((counts["pool_act1_boss"], counts["deaths_act1_boss"]), (16, 1))

    def test_size_and_pool_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            command = ["train_many.py", directory, "--device", "cpu", "--threads", "1",
                       "--collectors", "1", "--slots", "4"]
            with patch("sys.argv", command):
                args, _ = train_many.arguments()
            self.assertEqual((args.pool, args.practice, args.width, args.layers, args.heads), (256, .5, 64, 2, 4))
            source = Path(directory) / "old.pt"
            torch.save(dict(network={}), source)
            for flags, reason in [(["--practice", "nan"], "--practice"), (["--practice", "1.2"], "--practice"),
                                  (["--pool", "-1"], "--pool"), (["--heads", "3"], "divisible"),
                                  (["--layers", "0"], "--layers"),
                                  (["--start", str(source), "--heads", "8"], "requires --heads 4")]:
                with (self.subTest(flags=flags), patch("sys.argv", command + flags),
                      patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit)):
                    train_many.arguments()
                self.assertIn(reason, err.getvalue())

    def test_scratch_falls_back_to_system_temp(self):
        with (patch("train_many.arguments", return_value=(SimpleNamespace(scratch=None), None)),
              patch("signal.signal"), patch("os.access", return_value=False), patch("train_many.run") as run):
            train_many.main()
        folder = run.call_args.args[2]
        self.assertEqual(folder.parent, Path(tempfile.gettempdir()))
        self.assertFalse(folder.exists())

    def test_crash_keeps_checkpoint_and_removes_scratch(self):
        for name in (signal.SIGINT, signal.SIGTERM):
            self.addCleanup(signal.signal, name, signal.getsignal(name))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            scratch = folder / "scratch"
            path = folder / "checkpoint.pt"
            done = dict(seconds=1., moves=20, runs=1, batches=1, updates=1, pieces=2, seed=5, last_test=0.)
            torch.save(dict(done=done, acts=3, ascension=10), path)
            before = path.read_bytes()
            net = Table()
            start = net, torch.optim.Adam(net.parameters()), {}
            command = ["train_many.py", directory, "--scratch", str(scratch), "--device", "cpu"]
            with (patch("sys.argv", command), patch("train_many.RunSim"), patch("train_many.start", return_value=start),
                  patch("train_many.Workers") as workers, patch("train_many.save") as save,
                  patch("train_many.take_batches", side_effect=RuntimeError("failed update"))):
                with self.assertRaisesRegex(RuntimeError, "failed update"):
                    train_many.main()
                save.assert_not_called()
                workers.return_value.close.assert_called_once()
                self.assertEqual(workers.call_args.args[1].parent, scratch)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(scratch.iterdir()), [])
            self.assertIn('"state": "crashed"', (folder / "progress.html").read_text())

    def test_interrupted_average_leaves_no_plain_row(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            args = SimpleNamespace(folder=folder, device="cpu", eval_runs=1, slots=1, acts=3, ascension=10)
            pipe = Mock()
            pipe.recv.return_value = "network", 60., 512
            vocabs = dict(cards={}, enemies={}, run={}, encounters=[])
            net = Table()
            torch.save((net.state_dict(), net.state_dict()), folder / "test.pt")
            with (patch("train_many.RunNet", return_value=net),
                  patch("train_many.evaluate", side_effect=[dict(runs=1), SystemExit])):
                with self.assertRaises(SystemExit):
                    train_many.tester(args, folder, vocabs, pipe)
            self.assertFalse((folder / "tests.jsonl").exists())
            pipe.send.assert_not_called()

    def test_dead_worker_interrupts_wait(self):
        args = SimpleNamespace(collectors=1)
        workers = train_many.Workers(args, None, dict(seed=0))
        self.addCleanup(workers.close)
        for group, name in ((workers.collectors, "collector-0"), (workers.testers, "tester")):
            group.append(SimpleNamespace(name=name, exitcode=1))
            try:
                with self.assertRaisesRegex(RuntimeError, name):
                    workers.tested()
            finally:
                group.clear()

    def test_average(self):
        weights = dict(a=torch.tensor([1., 2.]), b=torch.tensor(3., dtype=torch.float64), c=torch.tensor(7))
        average = {k: v.clone() for k, v in weights.items()}
        for t in weights.values():
            t.add_(100)
        train_many.update_average(average, weights)
        torch.testing.assert_close(average["a"], torch.tensor([2., 3.]))
        train_many.update_average(average, weights)
        torch.testing.assert_close(average["a"], torch.tensor([2.99, 3.99]))
        self.assertAlmostEqual(average["b"].item(), 4.99)
        self.assertEqual(average["c"].item(), 7)

    def test_drop_only_decisions_older_than_six(self):
        rounds = iter([sample([0, 1]), sample([2, 3, 8, 9])])
        data, ages, counts = train_many.take_batches(lambda: next(rounds), 3, 9, [0])
        self.assertEqual((counts["dropped"], counts["eligible"]), (3, 3))
        self.assertEqual(ages.tolist(), [6, 1, 0])
        self.assertEqual(data.credits.tolist(), [1., 2., 3.])
        self.assertEqual(data.rows(torch.tensor([2, 0])).obs.source.tolist(), [3, 1])

    def test_whole_batches_and_distinct_pieces(self):
        rounds = iter([sample([4, 4]), sample([4, 5, 5], 1), sample([5])])
        data, ages, counts = train_many.take_batches(lambda: next(rounds), 4, 5, [0, 0])
        self.assertEqual((counts["batches"], counts["moves"], counts["eligible"]), (2, 512, 5))
        self.assertEqual(counts["elites_beaten_per_run"], .5)
        self.assertEqual(next(rounds)[1].versions.tolist(), [5])
        rows = data.rows(torch.tensor([4, 2, 0, 3, 1]))
        self.assertEqual(rows.obs.source.tolist(), [2, 0, 0, 1, 1])
        self.assertEqual(rows.piece.tolist(), [2, 1, 0, 1, 0])
        net = Table()
        optimizer = torch.optim.SGD(net.parameters(), lr=.001)
        args = SimpleNamespace(device="cpu", minibatch=2)
        stats = train_many.train(net, optimizer, data, ages, False, args)
        self.assertEqual((stats["learned"], stats["pieces"], stats["steps"]), (5, 3, 6))
        self.assertAlmostEqual(stats["mean_age"], .6)
        self.assertEqual(stats["max_age"], 1)

    def test_ages_exclude_minibatches_skipped_by_kl(self):
        _, finished, counts = sample([9, 8, 3, 3])
        finished.batch.chance[2:] = .1
        data, ages, _ = train_many.take_batches(lambda: (0, finished, counts), 4, 9, [0])
        net = Table()
        optimizer = torch.optim.SGD(net.parameters(), lr=.001)
        args = SimpleNamespace(device="cpu", minibatch=2)
        with patch("torch.randperm", return_value=torch.arange(4)):
            stats = train_many.train(net, optimizer, data, ages, False, args)
        self.assertEqual((stats["learned"], stats["mean_age"], stats["max_age"]), (2, .5, 1))

    def test_checkpoint_round_trip_and_hourly_copy(self):
        net = Table()
        optimizer = torch.optim.Adam(net.parameters(), lr=.0002)
        net.value.weight.sum().backward()
        optimizer.step()
        done = dict(seconds=3601.5, moves=1234, runs=32, batches=13, updates=5, pieces=67, seed=88, last_test=3000.)
        avg = {k: v + .1 for k, v in net.state_dict().items()}
        vocabs = dict(cards={}, enemies={}, run={}, encounters=[])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            args = SimpleNamespace(folder=path, device="cpu", elite_bonus=.1, acts=3, ascension=10)
            rng = random_state("cpu")
            torch.save(rng, path / "rng-1.pt")
            train_many.save(args, net, optimizer, vocabs, done, avg, 6, path)
            self.assertFalse((path / "checkpoint-001h.pt").samefile(path / "checkpoint.pt"))
            expected = torch.rand(5)
            saved = torch.load(path / "checkpoint.pt", weights_only=True)
            train_many.save(args, net, optimizer, vocabs, done | {"moves": 5555}, avg, 7, path)
            hourly = torch.load(path / "checkpoint-001h.pt", weights_only=True)
        self.assertEqual((hourly["done"], hourly["version"]), (done, 6))
        self.assertEqual((saved["done"], saved["version"]), (done, 6))
        self.assertEqual((saved["elite_bonus"], saved["acts"], saved["ascension"]), (.1, 3, 10))
        torch.testing.assert_close(saved["average"], avg)
        torch.testing.assert_close(saved["collector_rng"][1], rng)
        sim = SimpleNamespace(card_vocab={}, enemy_vocab={}, run_vocab={}, encounters=[])
        with patch("train_runs.RunNet", return_value=Table()):
            restored, opt, _ = train_many.start(sim, saved, "cpu", .0001)
        self.assertTrue(torch.equal(torch.rand(5), expected))
        torch.testing.assert_close(restored.state_dict(), net.state_dict())
        torch.testing.assert_close(opt.state_dict(), optimizer.state_dict())


def record_seeds(args, folder, index, *rest):
    """Record reservations inside each spawned collector, including games abandoned on stop."""
    def seeds(counter):
        with (args.folder / f"seeds-{index}").open("a", buffering=1) as file:
            for seed in training_seeds(counter):
                print(seed, file=file)
                yield seed

    with patch("sts2rl.collect.training_seeds", seeds):
        collect(args, folder, index, *rest)


@unittest.skipUnless(BENCH.is_file(), "Requires Sts2Bench")
class ManyTests(unittest.TestCase):
    def test_resume_before_size_settings_and_outside_heads(self):
        with (tempfile.TemporaryDirectory() as directory,
              train_many.RunSim([], slots=1, acts=3, ascension=10) as sim,
              patch("train_runs.copy_fight_weights")):
            net, opt, vocabs = train_many.start(sim, None, "cpu", .0001)
            net.value.value[0].weight.sum().backward()
            opt.step()
            original = {k: v for k, v in net.state_dict().items() if not k.startswith("outside_")}
            optimizer = opt.state_dict()
            old_count = sum(not name.startswith("outside_") for name, _ in net.named_parameters())
            del optimizer["param_groups"][0]["params"][old_count:]
            torch.save(dict(network=original, average={k: v + .1 for k, v in original.items()},
                            optimizer=optimizer, vocabs=vocabs, acts=3, ascension=10, **random_state("cpu")),
                       Path(directory) / "checkpoint.pt")
            command = ["train_many.py", directory, "--device", "cpu", "--threads", "1",
                       "--collectors", "1", "--slots", "4"]
            with patch("sys.argv", command):
                args, saved = train_many.arguments()
            restored, opt, _ = train_many.start_network(sim, saved, args)
            torch.testing.assert_close(restored.outside_scorer.state_dict(), net.scorer.state_dict())
            torch.testing.assert_close(restored.outside_value.state_dict(), net.value.state_dict())
            self.assertEqual(set(saved["average"]), set(restored.state_dict()))
            self.assertEqual(len(opt.state), 1)
            restored.outside_value.value[0].weight.sum().backward()
            opt.step()
            self.assertEqual(len(opt.state), 2)

    def test_wide_network_starts_saves_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            command = ["train_many.py", directory, "--device", "cpu", "--threads", "1", "--slots", "4",
                       "--collectors", "1", "--width", "128", "--layers", "4", "--heads", "8"]
            with patch("sys.argv", command):
                args, saved = train_many.arguments()
            self.assertIsNone(saved)
            with train_many.RunSim([], slots=1, acts=3, ascension=10) as sim:
                net, opt, vocabs = train_many.start_network(sim, saved, args)
                layers = net.transformer.transformer.layers
                self.assertEqual((len(layers), layers[0].self_attn.embed_dim, layers[0].self_attn.num_heads),
                                 (4, 128, 8))
                net.value.value[0].weight.sum().backward()
                opt.step()
                train_many.save(args, net, opt, vocabs, dict(seconds=1.), net.state_dict(), 1, folder)
                with patch("sys.argv", command):
                    args, saved = train_many.arguments()
                self.assertEqual((saved["width"], saved["layers"], saved["heads"]), (128, 4, 8))
                restored, optimizer, _ = train_many.start_network(sim, saved, args)
                torch.testing.assert_close(restored.state_dict(), net.state_dict())
                torch.testing.assert_close(optimizer.state_dict(), opt.state_dict())

            for flag, value in (("width", 64), ("layers", 2), ("heads", 4)):
                with (patch("sys.argv", command + ["--" + flag, str(value)]),
                      patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit)):
                    train_many.arguments()
                self.assertIn(f"requires --{flag} {saved[flag]}", err.getvalue())
            new = [*command[:1], str(folder / "new"), *command[2:], "--start", str(folder / "checkpoint.pt")]
            with (patch("sys.argv", new + ["--layers", "2"]),
                  patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit)):
                train_many.arguments()
            self.assertIn("requires --layers 4", err.getvalue())

    def test_killed_learner_releases_workers_and_simulators(self):
        def children(pid):
            path = Path(f"/proc/{pid}/task/{pid}/children")
            try:
                return [int(s) for s in path.read_text().split()]
            except FileNotFoundError:
                return []

        def wait_for(ready, seconds, message):
            deadline = perf_counter() + seconds
            while not ready():
                if perf_counter() >= deadline:
                    self.fail(message)
                sleep(.05)

        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory) / "scratch"
            command = [sys.executable, train_many.__file__, directory, "--device", "cpu", "--threads", "1",
                       "--collectors", "1", "--slots", "4", "--eval-runs", "64", "--hours", ".015",
                       "--scratch", str(scratch)]
            if not CHECKPOINT.is_file():
                source = Path(directory) / "start.pt"
                with (train_many.RunSim([], slots=1, acts=3, ascension=10) as sim,
                      patch("train_runs.copy_fight_weights")):
                    net, _, vocabs = train_many.start(sim, None, "cpu", .0001)
                torch.save(dict(network=net.state_dict(), vocabs=vocabs, ascension=10), source)
                command.extend(["--start", str(source)])
            workers = []
            with subprocess.Popen(command) as learner:
                try:
                    def both_playing():
                        self.assertIsNone(learner.poll())
                        workers[:] = [pid for pid in children(learner.pid) if children(pid)]
                        return len(workers) == 2

                    wait_for(both_playing, 40, "collector and tester did not start their simulators")
                    learner.send_signal(signal.SIGSTOP)
                    # One queued batch and the next one blocked on put().
                    wait_for(lambda: len(list(scratch.glob("*/batch-*.pt"))) >= 2, 10, "queue did not fill")
                    sleep(.2)
                    sims = [pid for worker in workers for pid in children(worker)]
                    self.assertEqual(len(sims), 2)
                    for pid in sims:
                        self.assertIn(b"Sts2Bench.dll", Path(f"/proc/{pid}/cmdline").read_bytes())
                    descendants = children(learner.pid) + sims
                finally:
                    learner.kill()
                    learner.wait()
            self.assertEqual(learner.returncode, -signal.SIGKILL)
            try:
                wait_for(lambda: all(not Path(f"/proc/{pid}").exists() for pid in descendants),
                         6, f"orphaned processes from {descendants}")
                self.assertEqual(list(scratch.iterdir()), [])
            except AssertionError:
                for pid in workers:
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                raise

    def train(self, folder, rate):
        command = ["train_many.py", str(folder), "--device", "cpu", "--acts", "3", "--ascension", "10",
                   "--collectors", "2", "--slots", "4", "--threads", "1", "--update", "64",
                   "--minibatch", "256", "--warmup-updates", "2", "--hours", ".02", "--eval-runs", "1",
                   "--learning-rate", str(rate)]
        previous = multiprocessing.active_children()
        groups = []
        train_close = train_many.close
        elapsed = 0.

        def log(path, row):
            nonlocal elapsed
            append(path, row)
            if row["version"] == 2:
                os.kill(os.getpid(), signal.SIGTERM)
            if row["version"] == 3:
                elapsed = 72.  # Reach the time limit after the first resumed update.

        def close(processes):
            groups.extend(p.pid for p in processes)
            train_close(processes)

        with (patch("sys.argv", command), patch("train_many.collect", record_seeds),
              patch("train_many.close", close), patch("train_many.append", log),
              patch("train_many.perf_counter", lambda: perf_counter() + elapsed)):
            train_many.main()
        self.assertEqual(multiprocessing.active_children(), previous)
        self.assertEqual(len(groups), 3)
        for pid in groups:
            with self.assertRaises(ProcessLookupError):
                os.killpg(pid, 0)
        saved = torch.load(folder / "checkpoint.pt", weights_only=True)
        self.assertTrue({"network", "average", "version", "optimizer", "vocabs", "done", "rng",
                         "cuda_rng", "elite_bonus", "acts", "ascension"} <= saved.keys())
        self.assertEqual(saved["optimizer"]["param_groups"][0]["lr"], rate)
        return saved

    def check_log(self, folder, done):
        with (folder / "log.csv").open() as file:
            rows = list(csv.DictReader(file))
        keys = """minutes moves runs next_seed warmup value_loss fight_entropy outside_entropy kl steps
                  learned pieces ended wins errors stalled waiting eligible moves_per_second elites_beaten_per_run
                  ended_act_1 ended_act_2 ended_act_3 ascension collectors version mean_age max_age dropped
                  wait_seconds learn_seconds play_seconds forward_seconds learning_rate bytes_per_decision data_seconds"""
        self.assertTrue(set(keys.split()) <= rows[0].keys())
        self.assertEqual([int(row["version"]) for row in rows], [1, 2, 3])
        self.assertEqual([int(row["warmup"]) for row in rows], [1, 1, 0])
        self.assertEqual([float(row["learning_rate"]) for row in rows], [.0001, .0001, .00005])
        self.assertEqual(int(rows[-1]["moves"]), done["batches"] * 4 * 64)
        self.assertEqual(int(rows[-1]["runs"]), done["runs"])
        self.assertTrue(all(int(row["errors"]) == 0 for row in rows))
        self.assertTrue(all(0 < int(row["bytes_per_decision"]) < 8000 for row in rows))
        self.assertTrue(all(float(row["data_seconds"]) > 0 for row in rows))
        tests = [json.loads(line) for line in (folder / "tests.jsonl").read_text().splitlines()]
        self.assertEqual([t["player"] for t in tests[-2:]], ["network", "average"])
        for row in tests[-2:]:
            self.assertEqual(row["moves"], done["moves"])
            self.assertEqual(row["minutes"], done["seconds"] / 60)
        page = (folder / "progress.html").read_text()
        self.assertIn('"state": "finished"', page)
        self.assertIn('"player": "average"', page)

    def test_stop_and_resume(self):
        for name in (signal.SIGINT, signal.SIGTERM):
            self.addCleanup(signal.signal, name, signal.getsignal(name))
        if not CHECKPOINT.is_file():
            self.enterContext(patch("train_runs.copy_fight_weights"))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            first = self.train(folder, .0001)
            second = self.train(folder, .00005)
            self.assertEqual((first["version"], second["version"]), (2, 3))
            for key in ("seconds", "moves", "batches", "updates", "runs", "pieces", "seed", "last_test"):
                self.assertGreater(second["done"][key], first["done"][key], key)
            self.assertEqual(second["done"]["last_test"], second["done"]["seconds"])
            self.assertEqual(set(second["collector_rng"]), {0, 1})
            seeds = []
            for i in range(2):
                reserved = (folder / f"seeds-{i}").read_text().splitlines()
                self.assertTrue(reserved)
                seeds.extend(reserved)
            self.assertEqual(len(set(seeds)), len(seeds))
            self.assertTrue(all(int(seed.removeprefix("train-")) < second["done"]["seed"] for seed in seeds))
            self.check_log(folder, second["done"])
