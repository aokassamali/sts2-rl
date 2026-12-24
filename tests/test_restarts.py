"""Run saves, replay and eviction in the local simulator."""
import random
import unittest

import torch

from sts2rl.practice import KINDS
from sts2rl.sim import BENCH, Restart, RunSim


GAME = ("restart-check-1", 99999)


def move(obs, rng):
    return rng.choice(obs.moves[2][0].nonzero().flatten().tolist())


@unittest.skipUnless(BENCH.is_file(), "Requires Sts2Bench")
class RestartTests(unittest.TestCase):
    def test_bad_requests(self):
        for capacity in (-1, 1.5):
            with self.assertRaises(ValueError):
                RunSim([], saves=capacity)
        with RunSim([Restart(1, 0)], slots=1) as sim:
            with self.assertRaisesRegex(ValueError, "Position 1"):
                sim.reset()

    def test_two_saves_in_one_step(self):
        with RunSim([GAME, GAME], slots=2, acts=3, ascension=10, saves=1) as sim:
            obs = sim.reset()
            rng = random.Random(1)
            for _ in range(340):
                obs, _ = sim.step([move(obs, rng)] * 2)
                if sim.saved:
                    break
            first, last = sim.saved
            self.assertEqual((first.kind, last.kind), ("act1_boss", "act1_boss"))
            self.assertEqual([(p.slot, p.number) for p in sim.saved], [(0, 0), (1, 1)])
            self.assertLess(first.id, last.id)
            self.assertEqual(sim.positions, {last.id: last})
            sim.step([1, 1])
            self.assertEqual(sim.saved, [])

    def test_all_kinds_and_continuation(self):
        def games():
            yield GAME
            yield "restart-check-2"
            yield Restart(positions[2], 12, exact=True)
            yield Restart(positions[-1].id, 2**64 - 1)

        positions, screens, moves = [], [], []
        rng = random.Random(1)
        with RunSim(games(), slots=1, acts=3, ascension=10, saves=3) as sim:
            obs = sim.reset()
            while True:
                moves.append(move(obs, rng))
                obs, (r,) = sim.step([moves[-1]])
                self.assertEqual((r.start, r.bosses_at_start), (None, 0))
                self.assertEqual((r.boss_step_at_start, r.boss_lost, r.boss_share), (0, 0, 0))
                if r.ended:
                    break
                if sim.saved:
                    p, = sim.saved
                    self.assertEqual((p.slot, p.number, p.act, p.floor, p.bosses_beaten),
                                     (0, r.number, r.act, r.floor, r.bosses_beaten))
                    self.assertEqual(r.boss_step, p.boss_step)
                    positions.append(p)
                    screens.append((obs, r.decisions))
            self.assertEqual(r.outcome, 1)
            self.assertEqual(r.boss_step, 4)
            self.assertEqual(tuple(p.kind for p in positions), KINDS)
            self.assertEqual([p.boss_step for p in positions], [0, 1, 1, 2, 2, 3])
            self.assertEqual([p.floor for p in positions], [16, 18, 32, 34, 47, 48])
            self.assertEqual([screen.run["choice"].item() for screen, _ in screens],
                             [sim.run_vocab["choice"][k] for k in ("rest", "event", "rest", "event", "rest", "map")])
            self.assertFalse(any(sim.save_skips.values()))
            self.assertEqual(list(sim.positions.values()), positions)

            obs = sim.reset()
            self.assertEqual(sim.saved, [])
            original, offset = screens[2]
            torch.testing.assert_close(obs.run, original.run, rtol=0, atol=0)
            self.assertEqual(sim.current_seeds, ["12"])
            later = []
            for i, action in enumerate(moves[offset:], 1):
                obs, (copy,) = sim.step([action])
                self.assertEqual((copy.number, copy.start, copy.bosses_at_start, copy.decisions),
                                 (2, positions[2].id, 1, i))
                self.assertEqual(copy.boss_step_at_start, 1)
                later.extend(sim.saved)
            self.assertEqual([p.kind for p in later], list(KINDS[3:]))
            self.assertTrue(all(p.number == 2 for p in later))
            self.assertEqual(copy._replace(number=0, start=None, bosses_at_start=0, boss_step_at_start=0, seed=r.seed,
                                           decisions=copy.decisions + offset), r)
            torch.testing.assert_close(obs.run, screens[-1][0].run, rtol=0, atol=0)
            self.assertEqual(obs.run["boss"].item(), obs.run["boss2"].item())
            obs, (second,) = sim.step([1])
            self.assertEqual((second.start, second.bosses_at_start, second.bosses_beaten, second.floor),
                             (positions[-1].id, 2, 2, 49))
            self.assertEqual((second.boss_step_at_start, second.boss_step), (3, 3))

    def test_reserved_before_eviction_and_decision_cap(self):
        games = [GAME, GAME, Restart(1, 11), Restart(1, 12)]
        with RunSim(games, slots=1, acts=3, ascension=10, max_decisions=340, saves=1) as sim:
            obs = sim.reset()
            for number in range(2):
                rng = random.Random(1)
                for _ in range(340):
                    obs, (r,) = sim.step([move(obs, rng)])
                    if sim.saved:
                        original = obs
                self.assertEqual((r.number, r.outcome), (number, 3))
                self.assertEqual(list(sim.positions), [number + 1])
            torch.testing.assert_close(obs.run, original.run, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "Position 1"):
                sim.step([1])
            for i in range(1, 12):
                obs, (r,) = sim.step([1 if obs.moves[2][0, 1] else 0])
                self.assertEqual((r.outcome, r.start, r.decisions), (0, 1, i))
