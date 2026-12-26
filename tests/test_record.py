"""Replay the same two real games through the recorder on one CPU thread."""
import gzip
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import record_games
from sts2rl.record import name
from sts2rl.run_training import forward
from sts2rl.sim import BENCH, RunSim


CHECKPOINT = Path(__file__).resolve().parents[1] / "results/training/boss-reward/boss/checkpoint.pt"
SEEDS = ("test-5", "test-4")


def read(path):
    with gzip.open(path) as stream:
        return list(map(json.loads, stream))


@unittest.skipUnless(BENCH.is_file() and CHECKPOINT.is_file(), "Requires Sts2Bench and the boss checkpoint")
class RecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.full, cls.repeat, cls.compact = (Path(tmp.name) / f"{key}.jsonl.gz" for key in ("full", "repeat", "compact"))
        cls.expected = {seed: [] for seed in SEEDS}
        cls.inventory = {}

        def run(path, detail):
            record_games.main([str(CHECKPOINT), str(path), "--seeds", *SEEDS, "--which", "average",
                               "--detail", detail, "--threads", "1", "--slots", "2", "--device", "cpu"])

        def observe(net, obs, device):
            scores, values = forward(net, obs, device)
            active = [i for i, seed in enumerate(sim.current_seeds) if seed is not None]
            for j, slot in enumerate(active):
                seed = sim.current_seeds[slot]
                legal = obs.moves[2][j].nonzero().flatten()
                chances = scores[j, legal].double().softmax(0).tolist()
                cls.expected[seed].append((values[j].item(), chances))
                deck = [name(cards[c]) + ("+" if level else "") for c, level in sim.details[slot]["view"]["deck"]]
                held = [name(relics[r]) for r in obs.run["relic_ids"][j].tolist() if r]
                cls.inventory[seed] = deck, held
            return scores, values

        with RunSim(SEEDS, slots=2, threads=1, acts=3, ascension=10, record=True) as sim:
            cards, relics = list(sim.card_vocab["card"]), list(sim.run_vocab["relic"])
            with patch.object(record_games, "RunSim", return_value=sim), patch.object(record_games, "forward", observe):
                run(cls.full, "full")
        run(cls.repeat, "full")
        run(cls.compact, "compact")
        cls.lines = read(cls.full)

    def test_legal_moves_chances_and_values(self):
        for line in self.lines:
            if line["type"] != "decision":
                continue
            value, expected = self.expected[line["seed"]][line["decision"] - 1]
            chances = [o["chance"] for o in line["options"]]
            self.assertTrue(math.isfinite(value))
            self.assertEqual(line["value"], value)
            self.assertEqual(len(chances), len(expected))
            for actual, wanted in zip(chances, expected):
                self.assertAlmostEqual(actual, wanted, places=12)
            self.assertAlmostEqual(sum(chances), 1., places=12)
            self.assertEqual(chances[line["picked"]], max(chances))

    def test_names_and_combat_state(self):
        texts = []
        for line in self.lines:
            self.assertNotRegex(json.dumps(line), r"<UNK>|<PAD>|(CARD|MONSTER|POWER|RELIC|POTION|EVENT)\.")
            if line["type"] != "decision":
                continue
            for option in line["options"]:
                text = option["text"]
                self.assertTrue(text.strip())
                self.assertRegex(text, "[a-zA-Z]")
                self.assertNotRegex(text, r"_|^[A-Z0-9]+$")
                texts.append(text)
            if line["in_fight"]:
                self.assertGreaterEqual(line["turn"], 1)
                self.assertEqual(set(line["piles"]), {"draw", "discard", "exhaust"})
                for card in line["hand"]:
                    self.assertTrue(card["name"])
                    self.assertIn("cost", card)
                for enemy in line["enemies"]:
                    self.assertTrue(enemy["name"])
                    for entry in enemy["powers"] + enemy["intents"]:
                        self.assertTrue(entry["name"])
        self.assertIn("End turn", texts)
        self.assertIn("Skip", texts)
        self.assertIn("Rest", texts)
        self.assertTrue(any(" on " in text for text in texts))
        self.assertTrue(any(text.startswith("Upgrade ") for text in texts))

    def test_game_order_inventory_and_fights(self):
        self.assertEqual(list(dict.fromkeys(line["seed"] for line in self.lines)), list(SEEDS))
        offset = 0
        for seed in SEEDS:
            lines = [line for line in self.lines if line["seed"] == seed]
            self.assertEqual(lines, self.lines[offset:offset + len(lines)])
            offset += len(lines)
            game = lines[-1]
            self.assertEqual(game["type"], "game")
            decisions = [line for line in lines if line["type"] == "decision"]
            self.assertEqual([d["decision"] for d in decisions], list(range(1, game["decisions"] + 1)))
            self.assertEqual((game["deck"], game["relics"]), self.inventory[seed])
            self.assertEqual((decisions[-1]["deck"], decisions[-1]["relics"]), self.inventory[seed])
            self.assertEqual((decisions[0]["event"], decisions[0]["gold"]), ("Neow", 99))
            fights = [line for line in lines if line["type"] == "fight"]
            self.assertEqual(len(lines), len(fights) + len(decisions) + 1)
            self.assertEqual([f["floor"] for f in fights],
                             list(dict.fromkeys(d["floor"] for d in decisions if d["in_fight"])))
            self.assertEqual(game["bosses"], [f["boss"] for f in fights if f["kind"] == "boss"])
            for fight in fights:
                self.assertIn(fight["kind"], ("normal", "elite", "boss"))
                self.assertTrue(fight["enemies"])
                self.assertGreater(fight["hp_before"], 0)
                self.assertGreaterEqual(fight["hp_after"], 0)
                self.assertGreaterEqual(fight["turns"], 1)
            self.assertEqual(fights[-1]["won"], game["won"])
            self.assertEqual(bool(game["killed_by"]), not game["won"])
            if game["won"]:
                self.assertEqual(len(game["bosses"]), 4)

    def test_byte_identical_in_different_files(self):
        self.assertEqual(self.full.read_bytes(), self.repeat.read_bytes())

    def test_compact_omits_only_combat_decisions(self):
        expected = [line for line in self.lines if not line.get("in_fight")]
        self.assertEqual(read(self.compact), expected)
        self.assertLess(self.compact.stat().st_size, self.full.stat().st_size)


class FormatTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(name("CARD.BASH"), "Bash")
        self.assertEqual(name("MONSTER.JAW_WORM"), "Jaw Worm")
        self.assertEqual(name("POWER.STRENGTH_POWER"), "Strength")
        self.assertEqual(name("StatusCard"), "Status Card")

    def test_reused_slot_and_out_of_order_endings(self):
        lines = [(0, dict(seed="a", type="decision")), (1, dict(seed="b", type="game")),
                 (1, dict(seed="c", type="game")), (0, dict(seed="a", type="game"))]
        output = io.BytesIO()
        record_games.write_games(lines, ["a", "b", "c"], output)
        self.assertEqual([json.loads(line)["seed"] for line in output.getvalue().splitlines()], list("aabc"))


if __name__ == "__main__":
    unittest.main()
