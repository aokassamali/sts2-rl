"""Compare exact and reseeded continuations of high-HP Ascension 10 runs on one CPU.

    taskset -c 11 nice -n 19 .venv-sts2/bin/python check_restarts.py --device cpu --batch 0

Run batches 0 through 4 for 500 positions and 2,000 distinct new luck seeds.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import count
from time import perf_counter

import numpy as np
import torch

from sts2rl.model import RunNet
from sts2rl.practice import KINDS
from sts2rl.run_training import forward
from sts2rl.sim import Restart, RunSim
from train_combat import tree


CHECKPOINT = "results/training/act1-night/a10-plain-2-small/checkpoint.pt"


def seed(i):
    return f"restart-check-{i}"


class CheckSim(RunSim):
    def _exchange(self, moves=None):
        self.frame = super()._exchange(moves)
        return self.frame

    def digests(self):
        # Result belongs to the preceding move. Check it separately, relative to the restart.
        fields = [self.frame[k].reshape(self.slots, -1).view(np.uint8)
                  for k in self._frame.names if k not in ("result", "boss_result", "boss_hp", "saved")]
        return [hashlib.sha256(row).digest() for row in np.concatenate(fields, axis=1)]

    def batch(self, games):
        # Each batch drains all slots and reservations. Keep the same process and pool.
        self._items = enumerate(games)
        self._empty = list(range(self.slots))
        return self.reset()


def network(sim):
    net = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters))
    net.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["network"])
    return net.eval()


def best(net, obs, active):
    if len(active) == len(obs.source):
        return forward(net, obs, "cpu")[0].argmax(1)
    rows = torch.tensor(active)
    scores, _ = forward(net, tree(lambda x: x[rows], obs), "cpu")
    moves = torch.zeros(len(obs.source), dtype=torch.long)
    moves[rows] = scores.argmax(1)
    return moves


def play(sim, net, games, counts, replay=None):
    obs = sim.batch(games)
    trace = defaultdict(list)
    saved = {}
    ends = Counter()
    while sum(ends.values()) < len(games):
        active = {i: game[0] for i, game in enumerate(sim._current) if game is not None}
        for p in sim.saved:
            assert active[p.slot] == p.number
            saved[p] = len(trace[p.number])
            counts[p.kind] += 1
        hashes = sim.digests()
        if replay is None:
            moves = best(net, obs, list(active)).tolist()
        else:
            moves = [0] * sim.slots
            for i, n in active.items():
                expected, moves[i], _ = replay[n][len(trace[n])]
                assert hashes[i] == expected, (games[n], len(trace[n]), "frame")
        obs, results = sim.step(moves)
        for i, n in active.items():
            r = results[i]
            assert not r.error, r
            assert r.decisions == len(trace[n]) + 1, r
            pos = games[n].position if isinstance(games[n], Restart) else None
            assert (r.start, r.bosses_at_start) == ((pos.id, pos.bosses_beaten) if pos else (None, 0))
            assert r.boss_step_at_start == (pos.boss_step if pos else 0)
            result = (r.outcome, r.hp, r.max_hp, r.floor, r.act, r.bosses_beaten, r.boss_step, r.boss_lost, r.boss_share)
            trace[n].append((hashes[i], moves[i], result))
            if r.ended:
                ends[r.outcome] += 1
    print(f"games={len(games)} decisions={sum(map(len, trace.values()))} outcomes={dict(ends)}", flush=True)
    return trace, saved


def sample(saved, n, batch):
    groups = {k: [] for k in KINDS}
    for p in saved:
        groups[p.kind].append(p)
    result = []
    for i in range(batch * n, batch * n + n):
        kind = KINDS[i % len(KINDS)]
        result.append(groups[kind].pop(0))
    return result


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x[0] != y[0]), min(len(a), len(b)))


@torch.inference_mode()
def check(batch, n, slots):
    start = perf_counter()
    counts = Counter()
    original_games = [(seed(100 * batch + i), 600) for i in range(n // 4 + 4)]
    with CheckSim([], slots=slots, threads=1, acts=3, ascension=10, saves=6 * n + slots) as sim:
        net = network(sim)
        original, saved = play(sim, net, original_games, counts)
        positions = sample(saved, n, batch)
        expected = [original[p.number][saved[p]:] for p in positions]
        exact = [Restart(p, original_games[p.number][0], exact=True) for p in positions]
        copies, _ = play(sim, net, exact, counts, expected)
        for i, game in enumerate(exact):
            assert copies[i] == expected[i], game
        print("exact", sum(map(len, expected)), dict(Counter(p.kind for p in positions)), flush=True)

        games = [Restart(p, seed(10000 + 4 * (batch * n + i) + j))
                 for j in range(4) for i, p in enumerate(positions)]
        copies, _ = play(sim, net, games, counts)
        for i, game in enumerate(games):
            assert copies[i][0][0] == expected[i % n][0][0], (game, "first frame")
        repeated, _ = play(sim, net, games[:n], counts, copies)
        diff = defaultdict(Counter)
        for i, p in enumerate(positions):
            a, b, again = copies[i], copies[i + n], repeated[i]
            assert a == again, (p, first_difference(a, again), "same luck")
            t = first_difference(a, b)
            diff[p.kind][t if t < max(len(a), len(b)) else "same"] += 1
        print("first difference", {k: dict(v) for k, v in diff.items()})
        print("saves", dict(counts), "skips", sim.save_skips, f"seconds={perf_counter() - start:.2f}")


@torch.inference_mode()
def speed(slots):
    def server(capacity):
        games = ((seed(i), 600) for i in count())
        return RunSim(games, slots=slots, threads=1, acts=3, ascension=10, saves=capacity)

    with server(0) as plain, server(256) as saving:
        net = network(plain)
        observations = {s: s.reset() for s in (plain, saving)}
        total, steps = Counter(), Counter()
        # Warm up both processes, then alternate which one goes first.
        for block in range(-6, 16):
            for sim in ((saving, plain) if block % 2 else (plain, saving)):
                start = perf_counter()
                elapsed = 0.
                for _ in range(128):
                    moves = forward(net, observations[sim], "cpu")[0].argmax(1)
                    before = perf_counter()
                    observations[sim], results = sim.step(moves)
                    elapsed += perf_counter() - before
                    for r in results:
                        assert not r.error, r
                if block >= 0:
                    total[sim] += perf_counter() - start
                    steps[sim] += elapsed
        decisions = slots * 16 * 128
        for sim in (plain, saving):
            print(f"saves={sim._saves} positions={len(sim.positions)} decisions={decisions} "
                  f"decisions/s={decisions / total[sim]:.1f} step_only/s={decisions / steps[sim]:.1f}")
        print(f"speed cost={1 - total[plain] / total[saving]:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--positions", type=int, default=100)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--speed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.speed:
        speed(args.slots)
    else:
        check(args.batch, args.positions, args.slots)
