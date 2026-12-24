"""Audit greedy A10 games, including reseeded starts before both final bosses.

    taskset -c 11 nice -n 19 .venv-sts2/bin/python check_boss_reward.py --device cpu --threads 1
"""
import argparse
from collections import Counter
from itertools import count
from math import isclose
from time import perf_counter

import torch

from sts2rl.model import RunNet
from sts2rl.reward import BOSS_REWARD, FLOOR_REWARD, LOSS_REWARD
from sts2rl.run_training import play_batch
from sts2rl.sim import Restart, RunSim


CHECKPOINT = "results/training/size-test/size/big/checkpoint.pt"
STARTS = {"full": 0, "final_boss_1": 2, "final_boss_2": 3}
FINALS = ("AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS")
GROUPS = {"THE_KIN_BOSS": ["KIN_FOLLOWER", "KIN_FOLLOWER", "KIN_PRIEST"],
          "KAISER_CRAB_BOSS": ["CRUSHER", "ROCKET"], "QUEEN_BOSS": ["QUEEN", "TORCH_HEAD_AMALGAM"]}


class Greedy(RunNet):
    """Give play_batch a distribution with all its mass on the top move."""
    def forward(self, obs):
        scores, value = super().forward(obs)
        top = scores.argmax(1, keepdim=True)
        return scores.fill_(-torch.inf).scatter_(1, top, 0.), value


class CheckSim(RunSim):
    def _exchange(self, moves=None):
        self.frame = super()._exchange(moves)
        return self.frame

    def step(self, moves):
        before = self.frame
        obs, results = super().step(moves)
        kinds = self.run_vocab["choice"]
        combat = (kinds["fight"], kinds["card_pick"])
        boss = self.run_vocab["room_type"]["boss"]
        for i, r in enumerate(results):
            assert r.outcome in (0, 1, 2), r
            floor = int(before["player"][i, 9])
            if not r.ended:
                assert self.frame["player"][i, 9] == r.floor, r
            # Floor numbers vary. A boss has no rooms ahead except for
            # the first final boss, whose only exit is the last boss.
            fight = 0
            if before["player"][i, 6] or before["enemy_ids"][i].any():
                act = int(before["act"][i])
                room = before["room_types"][i, 0]
                if not room:
                    fight = act if act < 3 else 4
                elif act == 3 and room == boss and not before["room_ahead"][i, 0, boss - 1, 1]:
                    fight = 3
            # A card selection during combat can hide the round and enemies.
            won = r.outcome == 1 or (not r.ended and self.frame["choice"][i] not in combat)
            kill = fight if won else 0
            loss = fight if r.outcome == 2 else 0
            name, hp = None, []
            if loss:
                name = self.encounters[before["boss"][i] - 1]
                hp = [(self.names[key], left, full) for key, left, full in self.frame["boss_hp"][i].tolist() if key]
                assert sorted(e for e, _, _ in hp) == GROUPS.get(name, [name.removesuffix("_BOSS")]), (name, hp)
            self.records.append((r, floor, kill, loss, name, hp))
        return obs, results


def removed(hp):
    """Use raw post-action HP, independent of the simulator's reward totals."""
    damage = total = 0
    for enemy, left, full in hp:
        if enemy == "TEST_SUBJECT":
            bars = (111, 212, 313)  # A10. Count all previous forms as defeated.
            total += sum(bars)
            damage += sum(bars[:bars.index(full) + 1]) - left
        elif enemy == "WATERFALL_GIANT" and full == 999999999:
            total += 250
            damage += 250  # Already knocked out, awaiting the explosion.
        else:
            total += full
            damage += full - left
    assert 0 <= damage <= total and total > 0, hp
    return damage / total


@torch.inference_mode()
def check(args):
    start = perf_counter()
    seeds = count()
    requested, finished, kills, deaths, finals = (Counter() for _ in range(5))
    starts = {}

    def supply(slot):
        seed = f"boss-check-{next(seeds)}"
        # Spread restarts over the run so later saves get sampled too.
        if slot % 2 == 0:
            for kind in ("final_boss_2", "final_boss_1"):
                if requested[kind] >= args.restarts or requested[kind] * args.games >= args.restarts * finished["full"]:
                    continue
                choices = [p for p in sim.positions.values() if p.kind == kind]
                if choices:
                    pos = choices[requested[kind] % len(choices)]
                    starts[seed] = kind
                    requested[kind] += 1
                    return Restart(pos, seed)
        return seed

    first, paid, reached = {}, Counter(), {}
    outside = decisions = 0
    worst = 0.
    with CheckSim(supply, slots=args.slots, threads=args.threads, acts=3, ascension=10, saves=64) as sim:
        saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        net = Greedy(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters),
                     width=saved["width"], layers=saved["layers"], heads=saved["heads"])
        net.load_state_dict(saved["network"])
        net.eval()
        sim.names = {i: k.removeprefix("MONSTER.") for k, i in sim.enemy_vocab["enemy"].items()}
        obs, steps = sim.reset(), [0] * args.slots
        while perf_counter() - start < args.seconds:
            sim.records = []
            moves, _, _, obs, _ = play_batch(net, sim, obs, args.device, steps)
            decisions += len(moves.reward)
            for record, reward in zip(sim.records, moves.reward.tolist(), strict=True):
                r, floor, kill, loss, name, hp = record
                n = r.number
                kind = starts.get(r.seed, "full")
                initial = STARTS[kind]
                assert (r.start is None) == (initial == 0) and r.boss_step_at_start == initial, r
                first.setdefault(n, floor)
                reached.setdefault(n, initial)
                if kill:
                    assert kill == reached[n] + 1, (r, kill, reached[n])
                    reached[n] = kill
                share = removed(hp) if loss else 0.
                assert (r.boss_step, r.boss_lost) == (reached[n], loss) and isclose(share, r.boss_share), record
                expected = (r.floor - floor) * FLOOR_REWARD + BOSS_REWARD[kill] + LOSS_REWARD[loss] * share
                assert isclose(reward, expected, abs_tol=1e-6), (r, reward, expected)
                paid[n] += reward
                if not r.ended:
                    continue

                beaten = range(initial + 1, reached.pop(n) + 1)
                total = (r.floor - first.pop(n)) * FLOOR_REWARD + sum(BOSS_REWARD[b] for b in beaten)
                total += LOSS_REWARD[loss] * share
                actual = paid.pop(n)
                assert isclose(actual, total, abs_tol=1e-6), (r, actual, total)
                worst = max(worst, abs(actual - total))
                finished[kind] += 1
                kills.update(beaten)
                if loss:
                    deaths[loss] += 1
                    if loss == 3:
                        finals[name] += 1
                    enemies = " ".join(f"{e}={h}/{m}" for e, h, m in hp)
                    print(f"{r.seed} {kind} boss={loss} {name} {enemies} share={share:.6f} "
                          f"reward={reward:.6f} total={actual:.6f}", flush=True)
                elif r.outcome == 2:
                    outside += 1
                else:
                    print(f"{r.seed} {kind} win reward={reward:.6f} total={actual:.6f}", flush=True)
            if finished["full"] >= args.games and all(finished[k] >= args.restarts for k in STARTS if k != "full"):
                break
    print(f"games={finished.total()} {dict(finished)} decisions={decisions} kills={dict(kills)} "
          f"wins={kills[4]} deaths={dict(deaths)} first_final_deaths={dict(finals)} other_deaths={outside} "
          f"max_total_error={worst:.3g} seconds={perf_counter() - start:.2f}")
    assert all(finals[name] >= 3 for name in FINALS) and kills[3] >= 3 and deaths[4] >= 3
    assert outside and all(finished[k] for k in STARTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=400, help="Full games")
    parser.add_argument("--restarts", type=int, default=64, help="Per final boss")
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--threads", type=int, choices=[1], default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    check(args)
