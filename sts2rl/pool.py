"""One collector's live positions, outstanding restarts and recent full-game deaths."""
from collections import Counter, deque
from typing import NamedTuple

import torch

from sts2rl.practice import KINDS, kind_shares, position_weights
from sts2rl.sim import Restart
from train_combat import LOST, WON


class Record(NamedTuple):
    wins: int = 0
    tries: int = 0


class PracticePool:
    def __init__(self, seeds, slots):
        self.seeds = seeds
        self.slots = slots
        self.positions = {kind: {} for kind in KINDS}
        self.history = deque(maxlen=1000)
        self.deaths = torch.zeros(len(KINDS), dtype=torch.long)
        # A reservation can outlive the position in the simulator's pool.
        self.starts = {}    # unique training seed -> starting kind
        self.attempts = {}  # game number -> kind -> save ID (zero for a refusal)
        self.counts = Counter()

    def shares(self):
        shares = kind_shares(self.deaths)
        for i, kind in enumerate(KINDS):
            if not self.positions[kind]:
                shares[i] = 0
        return shares / shares.sum() if shares.any() else shares

    def __call__(self, slot):
        seed = next(self.seeds)
        if slot >= self.slots or not any(self.positions.values()):
            return seed
        kind = KINDS[int(torch.multinomial(self.shares(), 1))]
        live = self.positions[kind]
        wins, tries = torch.tensor(list(live.values())).T
        index = int(torch.multinomial(position_weights(wins, tries), 1))
        self.starts[seed] = kind
        return Restart(list(live)[index], seed)

    def step(self, attempts, results):
        # Saves belong to the following observation, which may already be a new game.
        for save in attempts:
            self.attempts.setdefault(save.number, {})[save.kind] = save.id
            if not save.id:
                self.counts["saves_refused"] += 1
                continue
            live = self.positions[save.kind]
            if save.evicted:
                del live[save.evicted]
            live[save.id] = Record()
        for result in results:
            if result.start is not None:
                self.counts["restart_decisions"] += 1
            if result.ended:
                self.finish(result)

    def finish(self, result):
        saves = self.attempts.pop(result.number, {})
        if result.start is None:
            if result.outcome == LOST:
                for kind in reversed(saves):
                    if saves[kind]:
                        self.record_death(kind)
                        break
            return

        kind = self.starts.pop(result.seed)
        i = KINDS.index(kind)
        won = result.outcome == WON or (i + 1 < len(KINDS) and KINDS[i + 1] in saves)
        self.counts[f"restarts_ended_{kind}"] += 1
        self.counts[f"restarts_won_{kind}"] += int(won)
        live = self.positions[kind]
        if result.start in live:
            wins, tries = live[result.start]
            live[result.start] = Record(wins + won, tries + 1)

    def record_death(self, kind):
        if len(self.history) == self.history.maxlen:
            self.deaths[self.history[0]] -= 1
        i = KINDS.index(kind)
        self.history.append(i)
        self.deaths[i] += 1
        self.counts[f"deaths_{kind}"] += 1

    def report(self):
        counts, self.counts = self.counts, Counter()
        counts.update({f"pool_{kind}": len(live) for kind, live in self.positions.items()})
        return counts
