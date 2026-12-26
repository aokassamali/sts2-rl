"""Exercise the replay with a small recording, including a floor with no decisions."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from make_replay import inventory_changes, main, quiet_turns, replay


def recording(seed="example"):
    base = dict(type="decision", seed=seed, act=1, hp=34, max_hp=60, gold=51, potions=["Fire Potion"],
                deck=["Strike", "Defend", "Strike"], relics=["Burning Blood"], value=2.1,
                picked=1, in_fight=False)
    event = dict(base, floor=1, kind="event", room="Event", event="Neow",
                 options=[dict(text="Take Pear", chance=.3), dict(text="Take Anchor", chance=.7)])
    base["relics"] = [*base["relics"], "Anchor"]
    route = dict(base, floor=1, kind="map", room="Map",
                 options=[dict(text="Shop", room="Shop", chance=.1),
                          dict(text="Elite room", room="Elite room", chance=.9)])
    enemy = dict(name="Jaw Worm", hp=23, max_hp=40, block=2, powers=[dict(name="Strength", amount=1)],
                 intents=[dict(name="Attack", damage=6, hits=2)])
    combat = dict(base, floor=2, kind="fight", room="Elite room", turn=1, in_fight=True,
                  hand=[dict(name="Strike", type="Attack", cost=1, playable=True)],
                  options=[dict(text="End turn", chance=.04), dict(text="Strike on Jaw Worm", card="Strike",
                                                                  target=0, hand_index=0, chance=.96)],
                  energy=2, block=12, powers=[], enemies=[enemy], piles=dict(draw=1, discard=1, exhaust=0))
    fight = dict(type="fight", seed=seed, floor=2, act=1, kind="elite", turns=1, won=True, enemies=["Jaw Worm"])
    rest = dict(base, floor=4, kind="rest", room="Rest Site",
                options=[dict(text="Rest", chance=.25), dict(text="Upgrade Strike", card="Strike", chance=.75)])
    game = dict(type="game", seed=seed, act=1, floor=4, deck=["Strike+", "Defend", "Strike"], hp=0,
                max_hp=60, gold=51, relics=["Anchor"], potions=[], decisions=4, won=False,
                killed_by="Enemy", bosses=[], path=["Event", "Elite room", "Event", "Rest Site"])
    for i, row in enumerate([event, route, combat, rest], 1):
        row["decision"] = i
    return [event, route, combat, fight, rest, game]


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "games.jsonl.gz"
        self.out = Path(tmp.name) / "pages" / "replay.html"
        self.rows = recording()
        self.write(self.rows)

    def write(self, rows):
        with gzip.open(self.path, "wt", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)

    def page(self, *args):
        main([str(self.path), "--out", str(self.out), *args])
        html = self.out.read_text(encoding="utf-8")
        payload = re.search(r'<script id="replay-data" type="application/json">(.*?)</script>', html, re.S)
        script = re.search(r'<script>(.*?)</script>', html, re.S)
        return html, json.loads(payload[1]), script[1]

    def test_standalone_page_one_step_per_decision(self):
        html, data, _ = self.page()
        self.assertNotRegex(html.lower(), r"http|(?:href|src)\s*=|@import|url\(|<(?:img|link|iframe)\b|fetch\(")
        decisions = [r for r in self.rows if r["type"] == "decision"]
        self.assertEqual(len(data["steps"]), len(decisions))
        for step, original in zip(data["steps"], decisions):
            self.assertTrue(step["picked_text"].strip())
            self.assertEqual(step["picked_text"], original["options"][original["picked"]]["text"])
            self.assertEqual(step["decision"], original["decision"])
            self.assertEqual(step["value"], original["value"])
        self.assertEqual(data["game"], self.rows[-1])
        self.assertEqual(data["totals"], dict(floors=4, fights=1, elites=1, turns=1))
        self.assertEqual([r["index"] for r in data["floors"]], [0, 2, 3, 3])
        self.assertTrue(data["floors"][2]["automatic"])
        self.assertEqual(data["floors"][2]["act"], 1)
        self.assertEqual(data["floors"][2]["room"], "Event")
        self.assertEqual(data["changes"]["1"], [["Gained", "Anchor", 1]])
        self.assertIn(["Upgraded", "Strike+", 1], data["changes"]["4"])
        self.assertIn(["Lost", "Burning Blood", 1], data["changes"]["4"])

    def test_select_one_game(self):
        other = recording("another")
        other[-1].update(won=True, killed_by=None)
        self.write(self.rows + other)
        with self.assertRaisesRegex(ValueError, "--seed"):
            replay(self.path)
        with self.assertRaisesRegex(ValueError, "absent"):
            replay(self.path, "absent")
        _, data, _ = self.page("--seed", "another")
        self.assertTrue(data["game"]["won"])
        self.assertEqual({s["seed"] for s in data["steps"]}, {"another"})

    def test_missing_fight_decisions_and_bad_pick(self):
        self.write([row for row in self.rows if not row.get("in_fight")])
        with self.assertRaisesRegex(ValueError, "--detail full"):
            replay(self.path)
        self.rows[0]["options"][1]["text"] = ""
        self.write(self.rows)
        with self.assertRaisesRegex(ValueError, "picked option"):
            replay(self.path)

    def test_old_recording_and_escaped_names(self):
        self.rows[2]["hand"][0].pop("type")
        for key in ("hp", "max_hp", "gold", "path"):
            self.rows[-1].pop(key)
        unusual = "A & B </script><script>bad()</script>"
        self.rows[0]["options"][1]["text"] = unusual
        self.write(self.rows)
        html, data, _ = self.page()
        self.assertNotIn(unusual, html)
        self.assertEqual(data["steps"][0]["picked_text"], unusual)
        self.assertEqual([f["room"] for f in data["floors"]], ["Event", "Elite room", "Unknown room", "Rest Site"])

    def test_inventory_deltas_count_copies(self):
        before = dict(deck=["Bash", "Bash", "Strike"], relics=["Pear"])
        after = dict(deck=["Bash+", "Bash+", "Inflame"], relics=["Anchor"])
        self.assertCountEqual(inventory_changes(before, after), [
            ["Upgraded", "Bash+", 2], ["Removed", "Strike", 1], ["Gained", "Inflame", 1],
            ["Lost", "Pear", 1], ["Gained", "Anchor", 1]])

    def test_skip_only_repeated_fully_blocked_turns(self):
        turn = dict(self.rows[2], picked=0, picked_text="End turn")
        steps = [dict(deepcopy(turn), turn=i) for i in range(1, 8)]
        self.assertEqual(quiet_turns(steps), {1: dict(resume=5, turns=4)})
        steps[3]["block"] = 11
        self.assertEqual(quiet_turns(steps), {})
        steps[3]["block"] = 12
        steps[3]["enemies"][0]["hp"] -= 1
        self.assertEqual(quiet_turns(steps), {})

    @unittest.skipUnless(shutil.which("node"), "Node is unavailable")
    def test_page_javascript_parses(self):
        _, _, script = self.page()
        check = subprocess.run(["node", "--check"], input=script, text=True, capture_output=True)
        self.assertEqual(check.returncode, 0, check.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node is unavailable")
    def test_reveal_navigation_and_end_screen(self):
        html, data, script = self.page()
        ids = re.findall(r'\bid="([\w-]+)"', html)
        check = r"""
const assert = require("node:assert/strict");
const {ids, data, script} = JSON.parse(require("fs").readFileSync(0,"utf8"));
const controls = {};
let tick, key;
for (const id of ids) {
  controls[id] = {
    value:1, style:{}, children:[], setAttribute(){}, lastElementChild:{setAttribute(){}},
    querySelector(){return null}, click(){if (!this.disabled) this.onclick()}
  };
}
controls["replay-data"].textContent = JSON.stringify(data);
const document = {getElementById:id=>controls[id], addEventListener:(name,f)=>key=f};
const window = {innerWidth:1280, innerHeight:720, addEventListener(){}};
require("node:vm").runInNewContext(script, {
  window, document, setTimeout:f=>tick=f, clearTimeout:()=>tick=null
});
const {play, scene, network, slider, nextFight, nextFloor, forward, last, inventory} = controls;
play.click();
assert(!network.innerHTML.includes("rank selected"));
tick();
assert(network.innerHTML.includes("rank selected"));
tick();
assert.equal(slider.value,1);
key({key:" ",preventDefault(){}});
assert.equal(tick,null);
nextFight.click();
assert(scene.innerHTML.includes("card Attack selected"));
assert(scene.innerHTML.includes("enemy selected"));
assert(scene.innerHTML.includes("Attack 6 × 2"));
nextFloor.click();
assert(scene.innerHTML.includes("No decision"));
forward.click();
assert.equal(slider.value,3);
last.click();
assert(scene.innerHTML.includes("Run lost"));
assert(inventory.innerHTML.includes("Strike+"));
key({key:"ArrowLeft",preventDefault(){}});
assert(scene.innerHTML.includes("Upgrade Strike"));
"""
        inputs = json.dumps(dict(ids=ids, data=data, script=script))
        result = subprocess.run(["node", "-e", check], input=inputs, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
