"""Known counts for small, hand-written game recordings."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from summarise_games import main, ranked, render, summarise


SKIP = {"text": "Skip"}


def choice(seed, kind, picked, *options, act=1, **fields):
    return dict(type="decision", seed=seed, kind=kind, picked=picked, options=options, act=act, **fields)


def fight(seed, act, kind, turns=3, before=24, after=20):
    return dict(type="fight", seed=seed, act=act, kind=kind, turns=turns,
                hp_before=before, hp_after=after, won=after > 0)


def game(seed, act, floor, deck, killer=None, relics=(), **fields):
    return dict(type="game", seed=seed, act=act, floor=floor, deck=deck, relics=relics,
                won=killer is None, killed_by=killer, **fields)


def recording():
    bash = dict(text="Take Bash", card="Bash")
    inflame = dict(text="Take Inflame", card="Inflame")
    heal = dict(text="Rest")
    upgrade = dict(text="Upgrade Bash", card="Bash")
    chest = dict(text="Take Anchor", relic="Anchor")
    return [
        choice("a", "card_reward", 1, SKIP, bash, inflame),
        choice("a", "card_reward", 0, SKIP, inflame),
        choice("a", "rest", 1, heal, upgrade),
        choice("a", "shop", 2, dict(text="Leave shop"), dict(text="Buy Bash", card="Bash"),
               dict(text="Remove Bash", card="Bash"), dict(text="Remove Bash+", card="Bash+")),
        choice("a", "shop", 1, dict(text="Leave shop"), dict(text="Buy Inflame", card="Inflame"),
               dict(text="Buy Anchor", relic="Anchor")),
        choice("a", "treasure", 0, SKIP, chest),
        choice("a", "event", 1, chest, dict(text="Take Pear", relic="Pear"), event="Neow"),
        choice("a", "event", 0, dict(text="Hug"), dict(text="Give up"), event="Greeting"),
        fight("a", 1, "normal", 15, 30, 25),
        fight("a", 1, "elite"), fight("a", 1, "boss"),
        fight("a", 2, "boss"),
        fight("a", 3, "boss"), fight("a", 3, "boss"),
        game("a", 3, 49, ["Strike", "Bash+", "Bash", "Inflame+"],
             relics=["Pear", "Pear"], potions_used={"Fire Potion": 2}),
        choice("b", "rest", 0, heal, upgrade),
        choice("b", "card_reward", 1, SKIP, dict(text="Take Bash+", card="Bash+"), inflame),
        choice("b", "treasure", 1, SKIP, chest),
        choice("b", "event", 0, dict(text="Hug"), dict(text="Give up"), event="Greeting",
               relics=["Pear", "Anchor"]),
        choice("b", "rest", 0, dict(text="Dig"), upgrade, act=2),
        fight("b", 1, "normal", 16, 20, 23),
        fight("b", 1, "boss"), fight("b", 2, "elite"), fight("b", 2, "boss"),
        fight("b", 3, "boss"), fight("b", 3, "boss", after=0),
        game("b", 3, 49, ["Bash+", "Defend"], "Queen", ["Anchor"], potions_used={"Fire Potion": 1}),
        choice("c", "event", 1, dict(text="Hug"), dict(text="Give up"), event="Greeting"),
        fight("c", 1, "elite", after=0),
        game("c", 1, 7, ["Defend", "Defend"], "Raider", potions_used={}),
        fight("d", 1, "elite"), fight("d", 1, "elite"), fight("d", 1, "elite"), fight("d", 1, "elite"),
        fight("d", 1, "boss"), fight("d", 2, "boss"), fight("d", 3, "boss", after=0),
        game("d", 3, 48, ["Strike"], "Queen", potions_used={}),
        fight("e", 1, "boss", after=0),
        game("e", 1, 17, ["Strike"], "The Kin", potions_used={}),
    ]


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.lines = recording()
        self.data = summarise(self.lines)

    def test_game_totals_floors_and_endings(self):
        d = self.data
        results = [line for line in self.lines if line["type"] == "game"]
        self.assertEqual(d["games"], len(results))
        self.assertEqual(d["wins"], sum(g["won"] for g in results))
        self.assertEqual((d["wins"], d["losses"], d["win_rate"], d["average_last_floor"]), (1, 4, .2, 34))
        self.assertEqual(sum(r["games"] for r in d["floors"]), d["games"])
        self.assertEqual(sum(r["wins"] for r in d["floors"]), d["wins"])
        stages = {(r["act"], r["stage"]): r["games"] for r in d["endings"] if r["games"]}
        self.assertEqual(stages, {(1, "Before the boss"): 1, (1, "At the boss"): 1, (3, "First final boss"): 1,
                                  (3, "Second final boss"): 1, (3, "Won"): 1})
        self.assertEqual(sum(stages.values()), d["games"])
        self.assertEqual(d["killers"]["Queen"], dict(deaths=2, share=.5))
        self.assertEqual(sum(r["deaths"] for r in d["killers"].values()), d["losses"])

    def test_offers_are_not_purchases_or_removals(self):
        d = self.data
        for offers in (d["cards"], d["relic_choices"], d["upgrades"], *d["shop"].values()):
            for entry in offers.values():
                self.assertLessEqual(entry["taken"], entry["offered"])
                self.assertEqual(entry["rate"], entry["taken"] / entry["offered"])
        self.assertEqual(d["cards"]["Bash"], dict(taken=2, offered=2, rate=1.))
        self.assertEqual(d["cards"]["Inflame"], dict(taken=0, offered=3, rate=0.))
        self.assertEqual(d["card_rewards"]["skip_rate"], 1 / 3)
        self.assertEqual(d["shop"]["purchases"]["Inflame"]["taken"], 1)
        self.assertEqual(d["shop"]["purchases"]["Bash"]["taken"], 0)
        self.assertEqual(d["shop"]["removals"]["Bash"], dict(taken=1, offered=1, rate=1.))
        self.assertEqual(d["relic_choices"]["Anchor"], dict(taken=1, offered=3, rate=1 / 3))
        self.assertEqual(d["relic_choices"]["Pear"]["taken"], 1)

    def test_decks_and_relics(self):
        d = self.data
        wins, losses = d["decks"]["wins"], d["decks"]["losses"]
        self.assertEqual(wins["games"] + losses["games"], d["games"])
        self.assertEqual(wins["games"], d["wins"])
        self.assertEqual((wins["average_size"], wins["average_upgraded"], wins["average_shop_removals"]), (4, 2, 1))
        self.assertEqual(wins["cards"]["Bash"], dict(decks=1, share=1., copies=2, average_copies=2.))
        self.assertEqual(losses["cards"]["Defend"], dict(decks=2, share=.5, copies=3, average_copies=.75))
        self.assertEqual(losses["average_size"], 1.5)
        self.assertEqual(losses["average_upgraded"], .25)
        self.assertEqual(d["relics"]["Pear"], dict(games=2, wins=1, losses=1, win_rate=.5))
        self.assertEqual(d["relics"]["Anchor"]["games"], 1)

    def test_removals_require_a_selection_and_exclude_replacements(self):
        deck = ["Strike", "Strike", "Bash+", "Defend"]
        pick = dict(text="Choose Strike", card="Strike")
        lines = [
            choice("x", "map", 0, dict(text="Monster room"), deck=deck),
            fight("x", 1, "normal"),
            choice("x", "card_reward", 0, SKIP, deck=deck[:-1]),
            choice("x", "event", 0, dict(text="Overcome (Bash+)", cards=["Bash+"]),
                   event="Slippery Bridge", deck=deck),
            choice("x", "card_pick", 0, pick, deck=["Strike", "Strike", "Defend"]),
            choice("x", "rest", 0, dict(text="Upgrade Inflame", card="Inflame"),
                   deck=["Strike", "Inflame", "Defend"]),
            choice("x", "card_pick", 0, pick, deck=["Strike", "Inflame+", "Defend"]),
            choice("x", "card_pick", 0, dict(text="Choose Defend", card="Defend"),
                   deck=["Strike", "Inflame+", "Defend"]),
            game("x", 1, 8, ["Inflame+"], "Enemy"),
        ]
        d = summarise(lines + self.lines)["decks"]
        self.assertEqual(d["losses"]["removals"], 3)
        self.assertEqual(d["losses"]["shop_removals"], 0)
        self.assertEqual(d["losses"]["average_removals"], 3 / 5)
        self.assertEqual(d["wins"]["average_removals"], 1)

    def test_rest_sites_elites_and_fights(self):
        d = self.data
        rests = {(r["act"], r["action"]): r for r in d["rest_sites"]}
        self.assertEqual(rests[1, "rest"]["share"], .5)
        self.assertEqual(rests[1, "upgrade"]["count"], 1)
        self.assertEqual(rests[2, "other"]["share"], 1.)
        self.assertIsNone(rests[3, "rest"]["share"])
        self.assertEqual(d["upgrades"]["Bash"], dict(taken=1, offered=3, rate=1 / 3))
        for act, n in ((1, 4), (2, 3), (3, 3)):
            group = [r for r in d["elites"] if r["act"] == act]
            self.assertEqual(sum(r["games"] for r in group), n)
            self.assertEqual(sum(r["wins"] for r in group), 1)
        elites = {(r["act"], r["elites"]): r for r in d["elites"]}
        self.assertEqual(elites[1, "1"]["games"], 1)
        self.assertEqual(elites[1, "1"]["win_rate"], 1.)
        self.assertEqual(elites[1, "3+"]["games"], 1)
        self.assertEqual(elites[3, "0"]["win_rate"], 1 / 3)
        normal = next(r for r in d["fights"] if r["act"] == 1 and r["kind"] == "normal")
        self.assertEqual((normal["average_turns"], normal["average_hp_lost"], normal["long_fights"]), (15.5, 1, 1))
        self.assertEqual(d["fight_totals"]["long_fights"], 1)
        self.assertEqual(d["fight_totals"]["fights"], sum(r["type"] == "fight" for r in self.lines))

    def test_events_potions_and_ignored_fight_decisions(self):
        extra = [choice("a", "fight", 0, dict(potion="Fire Potion"), in_fight=True),
                 choice("a", "card_pick", 0, dict(text="Choose Bash", card="Bash"), in_fight=True)]
        self.assertEqual(summarise(extra + self.lines), self.data)
        self.assertEqual(self.data["events"]["Greeting"]["most_picked"], ["Hug"])
        self.assertEqual(self.data["events"]["Greeting"]["share"], 2 / 3)
        tie = summarise(self.lines + [choice("f", "event", 0, dict(text="Give up"), event="Greeting"),
                                     game("f", 1, 6, [], "Enemy")])
        self.assertEqual(tie["events"]["Greeting"]["most_picked"], ["Give up", "Hug"])
        self.assertIn("Give up<br>Hug (tie)", render(tie))
        self.assertEqual(self.data["potions"]["Fire Potion"], dict(uses=3, games=2, share=.4))
        old = summarise([game("old", 1, 4, ["Strike"], "Enemy", potions=["Fire Potion"])])
        self.assertNotIn("Most used potions", render(old))
        self.assertIsNone(old["decks"]["wins"]["average_size"])

    def test_thresholds_rerolls_and_small_samples(self):
        cards = [dict(text="Take Common", card="Common"), dict(text="Take Rare", card="Rare")]
        lines = []
        for i in range(20):
            seed = str(i)
            lines.extend([choice(seed, "card_reward", 1, SKIP, *cards[:1 + (i < 19)]),
                          game(seed, 1, 5, [], "Enemy", ["Held"] + (["Scarce"] if i < 19 else []))])
        lines.insert(0, choice("0", "card_reward", 2, SKIP, cards[0], dict(text="Reroll")))
        d = summarise(lines)
        self.assertEqual(d["card_rewards"]["rewards"], 20)
        self.assertEqual(d["cards"]["Common"]["offered"], 21)
        html = render(d)
        for key in ("Common", "Held"):
            self.assertIn(f'>{key}</th>', html)
        for key in ("Rare", "Scarce"):
            self.assertNotIn(f'>{key}</th>', html)
        sample = dict(tiny=dict(offered=1, rate=1.), large=dict(offered=20, rate=.1))
        self.assertEqual(ranked(sample, "rate", "offered")[0][0], "large")

    def test_card_tables_show_opposite_ends_of_the_ranking(self):
        lines = []
        for i in range(51):
            card = dict(text=f"Take Card {i}", card=f"Card {i}")
            for j in range(50):
                lines.append(choice("cards", "card_reward", int(j < i), SKIP, card))
        lines.append(choice("cards", "card_reward", 0, dict(text="Sacrifice"), card))
        lines.append(game("cards", 1, 4, [], "Enemy"))
        d = summarise(lines)
        self.assertEqual(len(d["cards"]), 51)
        rewards = d["card_rewards"]
        self.assertEqual(rewards["taken"] + rewards["skipped"] + rewards["sacrificed"], rewards["rewards"])
        self.assertEqual(rewards["sacrificed"], 1)
        section = render(d).split("Most taken</h3>")[1].split("At the shop</h3>")[0]
        high, low = section.split("Least taken</h3>")
        self.assertEqual(high.count('scope="row"'), 25)
        self.assertEqual(low.count('scope="row"'), 25)
        self.assertLess(high.index(">Card 50</th>"), high.index(">Card 49</th>"))
        self.assertLess(low.index(">Card 0</th>"), low.index(">Card 1</th>"))
        self.assertNotIn(">Card 25</th>", section)

    def test_thousand_game_totals(self):
        lines = (dict(line, seed=f'{i}-{line["seed"]}') for i in range(200) for line in self.lines)
        d = summarise(lines)
        self.assertEqual(d["games"], 1000)
        self.assertEqual(d["wins"], 200)
        self.assertEqual(d["cards"]["Inflame"], dict(taken=0, offered=600, rate=0.))
        self.assertEqual(d["decks"]["losses"]["cards"]["Defend"]["copies"], 600)
        self.assertEqual(sum(r["games"] for r in d["endings"]), 1000)
        self.assertIn("200 / 1,000", render(d))

    def test_cli_writes_both_files_and_escapes_names(self):
        self.lines[-1]["killed_by"] = "<script>oops</script> & friends"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.jsonl.gz"
            output = Path(directory) / "report"
            with gzip.open(path, "wt") as recording_file:
                for line in self.lines:
                    print(json.dumps(line), file=recording_file)
            main([str(path), "--out", str(output)])
            html = (output / "summary.html").read_text()
            self.assertEqual(json.loads((output / "summary.json").read_text()), summarise(self.lines))
        self.assertNotIn("http", html)
        self.assertNotIn("<script", html)
        self.assertIn("&lt;script&gt;oops&lt;/script&gt; &amp; friends", html)
        self.assertIn("Seen in, not caused by: games that last longer collect more relics.", html)
        self.assertIn('class="small"', html)
        self.assertIn("1 / 3", html)
        self.assertIn("width:33.3333%", html)
        sections = ["Where games end", "Cards it takes", "Decks", "Relics", "Rest sites", "Elites", "Fights",
                    "Potions and events"]
        positions = [html.index(title + "</h2>") for title in sections]
        self.assertEqual(positions, sorted(positions))

    def test_unfinished_and_duplicate_games(self):
        with self.assertRaisesRegex(ValueError, "Missing game"):
            summarise(self.lines[:-1])
        with self.assertRaisesRegex(ValueError, "Extra line"):
            summarise(self.lines + self.lines[-1:])


if __name__ == "__main__":
    unittest.main()
