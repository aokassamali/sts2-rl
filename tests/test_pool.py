"""Exercise the collector's practice supply without needing a simulator process."""
import multiprocessing
import random
import unittest
from unittest.mock import patch

import torch

from sts2rl.collect import training_supply
from sts2rl.pool import PracticePool, Record
from sts2rl.practice import KINDS, kind_shares, position_weights
from sts2rl.sim import BENCH, Restart, RunResult, RunSim, SaveAttempt
from tests.test_restarts import GAME, move


def result(number, game, outcome=2):
    seed, start = (game.seed, game.position) if isinstance(game, Restart) else (game, None)
    return RunResult(number, seed, outcome, 0, 80, 33, 1, None, start=start)


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.counter = multiprocessing.get_context("spawn").Value("q", 10)
        self.pool = training_supply(self.counter, slots=4, practice=.5, pool=256)

    def test_slots_empty_pool_and_shared_seeds(self):
        pool = self.pool
        self.assertEqual(pool(0), "train-10")
        self.assertFalse(pool.shares().any())
        pool.step([SaveAttempt(0, "act1_boss", 1, 0)], [])
        self.assertEqual([pool(i) for i in (3, 1, 0, 2)],
                         ["train-11", Restart(1, "train-12"), Restart(1, "train-13"), "train-14"])
        off = training_supply(self.counter, slots=4, practice=1., pool=0)
        state = torch.get_rng_state()
        self.assertEqual([next(off) for _ in range(4)], [f"train-{i}" for i in range(15, 19)])
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    @unittest.skipUnless(BENCH.is_file(), "Requires Sts2Bench")
    def test_slots_reserve_a_game_ahead_and_keep_the_reseeded_identity(self):
        seeds = iter([GAME] * 4 + [f"train-{i}" for i in range(4, 8)])
        pool = PracticePool(seeds, 1)
        with RunSim(pool, slots=2, acts=3, ascension=10, saves=1, max_decisions=340) as sim:
            obs = sim.reset()
            for _ in range(2):
                # Both slots have already reserved full games by the first save.
                self.assertEqual(sim.current_seeds, [GAME[0], GAME[0]])
                rng = random.Random(1)
                for _ in range(340):
                    obs, results = sim.step([move(obs, rng)] * 2)
                    pool.step(sim.attempts, results)
                self.assertEqual([r.outcome for r in results], [3, 3])
            self.assertEqual(sim.current_seeds, ["train-4", "train-5"])
            self.assertEqual(list(sim.positions), [4])
            _, (practice, full) = sim.step(obs.moves[2].long().argmax(1))
            self.assertEqual((practice.number, practice.seed, practice.start), (4, "train-4", 2))
            self.assertEqual((full.number, full.seed, full.start), (5, "train-5", None))

    def test_shares_mask_empty_kinds_after_applying_the_floor(self):
        pool = self.pool
        pool.step([SaveAttempt(0, "act2_start", 1, 0), SaveAttempt(1, "act2_boss", 2, 0)], [])
        pool.record_death("act2_boss")
        pool.record_death("final_boss_1")
        expected = kind_shares(torch.tensor([0, 0, 1, 0, 1, 0]))
        expected[[0, 3, 4, 5]] = 0
        torch.testing.assert_close(pool.shares(), expected / expected.sum())
        self.assertAlmostEqual(pool.shares().sum().item(), 1., places=6)

    def test_tries_at_end_and_next_kind_including_refusals(self):
        for i, kind in enumerate(KINDS):
            with self.subTest(kind=kind):
                pool = PracticePool(iter(["a", "b", "c"]), 1)
                pool.step([SaveAttempt(0, kind, 1, 0)], [])
                a, b, c = pool(0), pool(0), pool(0)
                live = pool.positions[kind]
                pool.step([], [result(1, a)])
                self.assertEqual(live[1], Record(0, 1))
                saves = [SaveAttempt(2, KINDS[i + 1], 0, 0)] if i + 1 < len(KINDS) else []
                pool.step(saves, [result(2, b, 0)])
                self.assertEqual(live[1], Record(0, 1))
                pool.step([], [result(2, b)])
                self.assertEqual(live[1], Record(int(bool(saves)), 2))
                pool.step([], [result(3, c, 1)])
                self.assertEqual(live[1], Record(1 + bool(saves), 3))
                counts = pool.report()
                self.assertEqual(counts["saves_refused"], len(saves))
                self.assertEqual(counts[f"restarts_ended_{kind}"], 3)
                self.assertEqual(counts[f"restarts_won_{kind}"], 1 + bool(saves))
                self.assertEqual(counts["restart_decisions"], 4)
                self.assertFalse(pool.deaths.any())
                self.assertFalse(pool.starts)

    def test_sampling_live_records_and_eviction_during_play(self):
        pool = self.pool
        pool.step([SaveAttempt(0, "act2_boss", 1, 0)], [])
        a, b = pool(0), pool(0)
        pool.step([], [result(1, a)])
        pool.step([SaveAttempt(2, "act2_boss", 2, 0)], [])
        with patch("torch.multinomial", wraps=torch.multinomial) as pick:
            pool(0)
        first, second = pick.call_args_list
        torch.testing.assert_close(first.args[0], pool.shares())
        expected = position_weights(torch.tensor([0, 0]), torch.tensor([1, 0]))
        torch.testing.assert_close(second.args[0], expected)
        pool.step([SaveAttempt(3, "act3_start", 3, 0), SaveAttempt(4, "act2_boss", 4, 1)], [])
        self.assertNotIn(1, pool.positions["act2_boss"])
        pool.step([], [result(3, b)])
        self.assertEqual(pool.positions["act2_boss"], {2: Record(), 4: Record()})
        counts = pool.report()
        self.assertEqual((counts["restarts_ended_act2_boss"], counts["restarts_won_act2_boss"]), (2, 1))
        self.assertEqual(pool.report()["restarts_ended_act2_boss"], 0)
        self.assertEqual(pool.report()["pool_act2_boss"], 2)

    def test_only_recent_full_deaths_after_a_save(self):
        pool = self.pool
        pool.step([SaveAttempt(0, "act1_boss", 1, 0), SaveAttempt(0, "act2_start", 2, 0)],
                  [result(0, "a")])
        for number, outcome in enumerate([1, 3, 4], 1):
            pool.step([SaveAttempt(number, "act2_start", 2 + number, 0)], [result(number, "b", outcome)])
        pool.step([], [result(4, "c")])
        for n in range(999):
            pool.record_death("act2_boss")
        self.assertEqual(pool.deaths.tolist(), [0, 1, 999, 0, 0, 0])
        pool.record_death("final_boss_2")
        self.assertEqual(pool.deaths.tolist(), [0, 0, 999, 0, 0, 1])
        self.assertEqual(pool.report()["deaths_act2_start"], 1)
