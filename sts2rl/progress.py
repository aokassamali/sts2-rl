"""Write a page that shows how a training run is going. Open progress.html in a browser."""
import csv
import json
import time

from sts2rl.practice import KINDS


def _buckets(rows, keys, count=150):
    """Average neighboring log rows so a long run stays readable."""
    size = max(1, -(-len(rows) // count))
    groups = [rows[i:i + size] for i in range(0, len(rows), size)]

    def average(group, key):
        values = [float(r[key]) for r in group if r.get(key) not in (None, "")]
        return sum(values) / len(values) if values else None

    return [{k: average(g, k) for k in keys} for g in groups]


def _practice(rows, acts):
    """Use totals from the measured updates, before chart bucketing."""
    def total(key):
        return sum(int(r.get(key) or 0) for r in rows)

    decisions = [total(f"decisions_act_{a}") for a in range(1, acts + 1)]
    played = sum(decisions)
    if played:
        restarts = [dict(kind=k, tries=total(f"restarts_ended_{k}"), wins=total(f"restarts_won_{k}"))
                    for k in KINDS]
        return dict(acts=[n / played for n in decisions], restarts=restarts)


def _bosses(rows, acts, ascension):
    """Weight each update's mean by deaths, omitting updates before measurement."""
    rows = [r for r in rows if r.get("boss_deaths_1") not in (None, "")]
    if not rows:
        return
    names = {1: "Act 1"}
    if acts >= 2:
        names[2] = "Act 2"
    if acts == 3:
        if ascension == 10:
            names[3] = "First final"
        names[4] = "Last"
    losses = []
    for boss, name in names.items():
        counts = [int(r[f"boss_deaths_{boss}"]) for r in rows]
        deaths = sum(counts)
        total = sum(n * float(r[f"boss_share_{boss}"]) for n, r in zip(counts, rows) if n)
        losses.append(dict(name=name, deaths=deaths, share=total / deaths if deaths else None))
    kills = sum(int(r["first_final_kills"]) for r in rows) if 3 in names else None
    return dict(losses=losses, first_final_kills=kills)


def write_page(folder, state, seconds, limit, tune=None):
    """state is training, testing, finished, stopped or crashed."""
    log = folder / "log.csv"
    rows = list(csv.DictReader(log.read_text().splitlines())) if log.exists() else []
    tests = folder / "tests.jsonl"
    keys = ("minutes", "win_rate", "entropy")
    if tune:
        keys = ("minutes", "fight_entropy", "outside_entropy", "value_loss", "moves_per_second",
                "elites_beaten_per_run", "ended", "wins", "errors")
    data = dict(name=folder.name.replace("-", " "), state=state, seconds=seconds, limit=limit, updated=time.time(),
                moves=int(rows[-1]["moves"]) if rows else 0, log=_buckets(rows, keys),
                tests=[json.loads(line) for line in tests.read_text().splitlines()] if tests.exists() else [])
    if tune:
        data["tune"] = tune
        data["practice"] = _practice(rows, tune.get("acts", 1))
        data["bosses"] = _bosses(rows, tune.get("acts", 1), tune.get("ascension", 0))
    page = folder / "progress.tmp"
    template = PAGE
    if tune:
        acts = tune.get("acts", 1)
        template = PAGE.replace("Fight training", "Act 1 training" if acts == 1 else f"Acts 1–{acts} training")
    page.write_text(template.replace("__DATA__", json.dumps(data).replace("<", "\\u003c")), encoding="utf-8")
    page.replace(folder / "progress.html")


PAGE = """<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="60">
<title>Fight training</title>
<style>
:root { color-scheme: light; --page: #f7f7f7; --card: #ffffff; --ink: #191919; --muted: #666666;
  --grid: #e6e6e6; --line: #257de0; --average: #b4560d; --track: #cce3fd; }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --page: #111111; --card: #191919;
  --ink: #efefef; --muted: #9c9c9c; --grid: #2e2e2e; --line: #338ced; --average: #ffab62; --track: #0e3d7e; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 15px/1.5 system-ui, sans-serif; }
main { max-width: 1080px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 24px; margin: 0; }
h2 { font-size: 16px; margin: 0; }
p { margin: 4px 0 0; }
.muted { color: var(--muted); }
.meter { height: 8px; border-radius: 4px; background: var(--track); margin: 16px 0 24px; overflow: hidden; }
.meter div { height: 100%; border-radius: 4px; background: var(--line); }
.grid { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(min(100%, 440px), 1fr)); }
.tiles { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); margin-bottom: 16px; }
.card { background: var(--card); border-radius: 12px; padding: 20px; position: relative; min-width: 0; }
.value { font-size: 32px; font-weight: 600; line-height: 1.2; margin-top: 4px; }
.hero .value { font-size: 52px; }
svg { display: block; width: 100%; height: auto; margin-top: 12px; outline-offset: 4px; }
svg text { font: 12px system-ui, sans-serif; fill: var(--muted); }
svg text.end { fill: var(--ink); font-weight: 600; }
.tip { position: absolute; pointer-events: none; background: var(--card); border: 1px solid var(--grid);
  border-radius: 8px; padding: 6px 10px; font-size: 13px; white-space: nowrap; box-shadow: 0 2px 8px #0002; }
.tip b { display: block; font-size: 15px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; margin-top: 12px; font-size: 14px; }
th, td { text-align: right; padding: 6px 8px; border-top: 1px solid var(--grid); font-variant-numeric: tabular-nums; }
th { color: var(--muted); font-weight: 500; border-top: 0; }
th:first-child, td:first-child { text-align: left; }
</style>
<main>
  <h1 id="title"></h1>
  <p class="muted" id="when"></p>
  <div class="meter"><div id="meter"></div></div>
  <div class="tiles" id="tiles"></div>
  <div class="grid" id="charts"></div>
  <div class="card" style="margin-top:16px"><h2 id="groupTitle">Win rate by enemy group</h2>
    <p class="muted" id="tablenote"></p><div class="scroll"><table id="groups"></table></div></div>
  <div class="card" style="margin-top:16px"><h2>Every test so far</h2>
    <div class="scroll"><table id="tests"></table></div></div>
</main>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const pct = x => (100 * x).toFixed(1) + "%";
const span = s => { const m = Math.max(0, Math.round(s / 60)); return m >= 60 ? `${Math.floor(m / 60)}h ${m % 60}m` : `${m}m`; };
const clock = s => new Date(s * 1000).toLocaleTimeString([], {hour: "numeric", minute: "2-digit"});
const compact = n => Intl.NumberFormat("en", {notation: "compact", maximumFractionDigits: 1}).format(n);
function el(tag, text, cls) { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; }

const age = Date.now() / 1000 - D.updated, running = D.state === "training" || D.state === "testing";
const stale = running && age > 600;
$("title").textContent = D.name[0].toUpperCase() + D.name.slice(1) + ": " + (stale ? "may have stopped" : ({training: "training", testing: "training (testing right now)",
  finished: "finished", stopped: "stopped early", crashed: "stopped on an error"})[D.state]);
$("when").textContent = `${span(D.seconds)} of ${span(D.limit)} done. ` +
  (running && !stale ? `Ends about ${clock(D.updated + D.limit - D.seconds)}. ` : "") + `Last update ${clock(D.updated)}.`;
$("meter").style.width = Math.min(100, 100 * D.seconds / D.limit) + "%";

const byName = name => D.tests.find(t => t.player === name);
const net = D.tests.filter(t => t.player === "network" || t.player === "untrained");
const last = net[net.length - 1], cards = byName("random cards"), random = byName("random");
function tile(label, value, note, hero) {
  const c = el("div", null, "card" + (hero ? " hero" : ""));
  c.append(el("div", label, "muted"), el("div", value, "value"), el("p", note, "muted")); $("tiles").append(c);
}
function chart(title, note, points, fmt, refs, lo, hi, average = []) {
  const card = el("div", null, "card"); card.append(el("h2", title), el("p", note, "muted")); $("charts").append(card);
  if (!points.length) { card.append(el("p", "No data yet.", "muted")); return; }
  if (average.length) {
    const plain = el("span", "━ Network"), avg = el("span", "┄ Average");
    plain.style.color = "var(--line)"; avg.style.color = "var(--average)";
    card.append(plain, "  ", avg);
  }
  const W = 480, H = 250, L = 44, R = 54, T = 14, B = 34, ns = "http://www.w3.org/2000/svg";
  const s = document.createElementNS(ns, "svg"); s.setAttribute("viewBox", `0 0 ${W} ${H}`); s.setAttribute("tabindex", "0");
  s.setAttribute("role", "img"); s.setAttribute("aria-label", `${title}. Latest: ${fmt(points[points.length - 1].y)}`);
  const add = (tag, a, text) => { const e = document.createElementNS(ns, tag); for (const k in a) e.setAttribute(k, a[k]); if (text != null) e.textContent = text; s.append(e); return e; };
  const xmax = Math.max(points[points.length - 1].x, 1), x = v => L + (W - L - R) * v / xmax, y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  for (let i = 0; i <= 4; i++) { const v = lo + (hi - lo) * i / 4;
    add("line", {x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "var(--grid)"}); add("text", {x: L - 8, y: y(v) + 4, "text-anchor": "end"}, fmt(v, true)); }
  const step = [1, 2, 5, 10, 15, 30, 60, 120].find(k => xmax / k <= 6) || 240;
  for (let v = 0; v <= xmax; v += step) add("text", {x: x(v), y: H - 12, "text-anchor": "middle"}, step >= 60 ? `${v / 60}h` : `${v}m`);
  for (const r of refs) { add("line", {x1: L, x2: W - R, y1: y(r.y), y2: y(r.y), stroke: "var(--muted)", "stroke-width": 1.5, "stroke-dasharray": "6 4"});
    add("text", {x: L + 6, y: y(r.y) + 15}, `${r.name} ${fmt(r.y)}`); }
  add("polyline", {points: points.map(p => `${x(p.x)},${y(p.y)}`).join(" "), fill: "none", stroke: "var(--line)", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round"});
  if (average.length) {
    const a = average[average.length - 1];
    add("polyline", {points: average.map(p => `${x(p.x)},${y(p.y)}`).join(" "), fill: "none", stroke: "var(--average)", "stroke-width": 2, "stroke-dasharray": "6 4"});
    add("circle", {cx: x(a.x), cy: y(a.y), r: 4, fill: "var(--average)"});
  }
  const e = points[points.length - 1];
  add("circle", {cx: x(e.x), cy: y(e.y), r: 5, fill: "var(--line)", stroke: "var(--card)", "stroke-width": 2});
  add("text", {x: x(e.x) + 9, y: y(e.y) + 4, class: "end"}, fmt(e.y));
  const cross = add("line", {y1: T, y2: H - B, stroke: "var(--muted)", visibility: "hidden"}), dot = add("circle", {r: 5, fill: "var(--line)", stroke: "var(--card)", "stroke-width": 2, visibility: "hidden"});
  const tip = el("div", null, "tip"); tip.hidden = true; card.append(s, tip); let at = points.length - 1;
  function show(i) { at = i; const p = points[i]; for (const m of [cross, dot]) m.setAttribute("visibility", "visible");
    cross.setAttribute("x1", x(p.x)); cross.setAttribute("x2", x(p.x)); dot.setAttribute("cx", x(p.x)); dot.setAttribute("cy", y(p.y));
    tip.replaceChildren(el("b", fmt(p.y)), el("span", `after ${span(p.x * 60)}`, "muted")); tip.hidden = false;
    const a = average.find(a => a.x === p.x);
    if (a) tip.prepend(el("div", `Average ${fmt(a.y)}`));
    const k = s.clientWidth / W, left = s.offsetLeft + x(p.x) * k; tip.style.top = s.offsetTop + y(p.y) * k - 58 + "px";
    tip.style.left = Math.min(Math.max(4, left - tip.offsetWidth / 2), card.clientWidth - tip.offsetWidth - 4) + "px"; }
  function hide() { tip.hidden = true; for (const m of [cross, dot]) m.setAttribute("visibility", "hidden"); }
  s.addEventListener("pointermove", ev => { const b = s.getBoundingClientRect(), v = ((ev.clientX - b.left) / b.width * W - L) / (W - L - R) * xmax;
    show(points.reduce((best, p, i) => Math.abs(p.x - v) < Math.abs(points[best].x - v) ? i : best, 0)); });
  s.addEventListener("pointerleave", hide); s.addEventListener("focus", () => show(at)); s.addEventListener("blur", hide);
  s.addEventListener("keydown", ev => { const d = {ArrowLeft: -1, ArrowRight: 1}[ev.key]; if (d) { ev.preventDefault(); show(Math.min(points.length - 1, Math.max(0, at + d))); } });
}
function table(id, head, rows) { const h = el("tr"); head.forEach(t => h.append(el("th", t)));
  $(id).append(h, ...rows.map(r => { const tr = el("tr"); r.forEach(t => tr.append(el("td", t))); return tr; })); }
const whole = (x, tick) => tick ? Math.round(100 * x) + "%" : pct(x);
if (D.tune) {
  const {first, last: end, rules, acts = 1} = D.tune;
  const seeds = first === end ? first : `${first} through ${end}`;
  const average = D.tests.filter(t => t.player === "average");
  const tests = D.tests.filter(t => ["network", "untrained", "average"].includes(t.player));
  function testChart(title, note, value, fmt, refs, lo, hi) {
    const points = rows => rows.filter(t => value(t) != null).map(t => ({x: t.minutes, y: value(t)}));
    chart(title, note, points(net), fmt, refs, lo, hi, points(average));
  }
  function testTable(head, row) {
    if (average.length) table("tests", ["Player", ...head], tests.map(t => [t.player, ...row(t)]));
    else table("tests", head, net.map(row));
  }
  const number = n => n == null ? "—" : n.toFixed(1);
  const rate = n => n == null ? "—" : pct(n);
  $("tablenote").textContent = `Latest evaluation on ${seeds} at Ascension ${D.tune.ascension ?? 0}`;
  if (acts === 1) {
    const note = rules == null ? "No saved rules score for these seeds" : `Rules player cleared ${pct(rules)}`;
    const refs = rules == null ? [] : [{name: "Rules", y: rules}];
    tile("Act 1 clears", rate(last?.clear_rate), note, true);
    tile("Reached the boss", rate(last?.reached), seeds);
    tile("HP at the boss", number(last?.boss_hp), "Average on arrival");
    tile("Choices played", compact(D.moves), "While training");
    testChart("Act 1 clears", `${seeds}, favorite move. ${note}.`, t => t.clear_rate, whole, refs, 0, 1);
    testChart("Reached the boss", seeds, t => t.reached, whole, [], 0, 1);
    testChart("Mean floor", seeds, t => t.floor, number, [], 1, 17);
    testChart("HP at the boss", "Among runs reaching the boss", t => t.boss_hp, number, [], 0,
      Math.max(80, ...tests.map(t => t.boss_hp ?? 0)));
    testChart("Elites beaten per run", seeds, t => t.elites_beaten_per_run, x => x.toFixed(2), [], 0,
      Math.max(1, ...tests.map(t => t.elites_beaten_per_run ?? 0)) * 1.1);
    $("groupTitle").textContent = "Wins by boss";
    table("groups", ["Boss", "Assigned", "Reached", "Wins"], Object.entries(last?.bosses || {}).map(([name, b]) =>
      [name.toLowerCase().replaceAll("_", " "), b.assigned, b.reached, b.wins]));
    testTable(["Trained for", "Choices", "Cleared", "Reached boss", "Floor", "Boss HP", "Elites fought/run",
      "Beaten/run", "Taken/offered", "Healed", "Stalls", "Errors"],
      t => [span(t.minutes * 60), compact(t.moves), rate(t.clear_rate), rate(t.reached), number(t.floor),
        number(t.boss_hp), number(t.elites_fought_per_run), number(t.elites_beaten_per_run),
        t.elite_offers == null ? "—" : t.elites_taken + "/" + t.elite_offers, rate(t.heal_rate), t.stalled, t.errors]);
  } else {
    const earlier = Array.from({length: acts - 1}, (_, i) => i);
    tile("Win rate", rate(last?.win_rate), seeds, true);
    for (const i of earlier) tile(`Act ${i+1} clears`, rate(last?.acts[i].clear_rate), seeds);
    tile("Choices played", compact(D.moves), "While training");
    testChart(`Wins (Act ${acts} clears)`, seeds, t => t.win_rate, whole, [], 0, 1);
    for (const i of earlier) {
      testChart(`Act ${i+1} clears`, seeds, t => t.acts[i].clear_rate, whole, [], 0, 1);
    }
    testChart("Mean floor", seeds, t => t.floor, number, [], 1, 17 * acts);
    $("groupTitle").textContent = "Progress by act";
    table("groups", ["Act", "Entered", "Reached boss", "Cleared", "Elites fought/entry", "Beaten/entry",
      "Taken/offered", "Healed"], (last?.acts || []).map(a => [a.act, rate(a.reached), rate(a.reached_boss),
        rate(a.clear_rate), number(a.elites_fought_per_run), number(a.elites_beaten_per_run),
        a.elites_taken + "/" + a.elite_offers, rate(a.heal_rate)]));
    testTable(["Trained for", "Choices", ...earlier.map(i => `Act ${i+1} clears`), "Wins", "Floor", "Stalls", "Errors"],
      t => [span(t.minutes * 60), compact(t.moves), ...earlier.map(i => rate(t.acts[i].clear_rate)),
        rate(t.win_rate), number(t.floor), t.stalled, t.errors]);
  }
  const won = D.log.filter(r => r.ended > r.errors).map(r => ({x: r.minutes, y: r.wins / (r.ended - r.errors)}));
  chart(acts === 1 ? "Training clears" : "Training wins", "Full games only, excluding errors", won, whole, [], 0, 1);
  if (D.practice) {
    const card = el("div", null, "card"), grid = el("table");
    const shares = D.practice.acts.map((share, i) => `Act ${i + 1} ${pct(share)}`).join(" · ");
    grid.id = "restarts";
    card.append(el("h2", "Restarts by kind"), el("p", "Decisions by act  ·  " + shares, "muted"), grid);
    $("charts").append(card);
    table("restarts", ["Start", "Tries", "Won"], D.practice.restarts.map(r =>
      [r.kind.replaceAll("_", " ").replace("act", "Act ").replace("final", "Final"),
        r.tries.toLocaleString(), r.tries ? pct(r.wins / r.tries) : "—"]));
  }
  if (D.bosses) {
    const card = el("div", null, "card"), grid = el("table");
    grid.id = "bossLosses";
    const kills = D.bosses.first_final_kills;
    const note = "Full games since tracking began" + (kills == null ? "" : " · First final boss kills " + kills.toLocaleString());
    card.append(el("h2", "Boss fights in training"), el("p", note, "muted"), grid);
    $("charts").append(card);
    table("bossLosses", ["Boss", "Deaths", "Mean HP removed on loss"],
      D.bosses.losses.map(b => [b.name, b.deaths.toLocaleString(), rate(b.share)]));
  }
  function practice(title, note, key, digits) {
    const points = D.log.filter(r => r[key] != null).map(r => ({x: r.minutes, y: r[key]}));
    chart(title, note, points, x => x.toFixed(digits), [], 0, Math.max(10 ** -digits, ...points.map(p => p.y)) * 1.1);
  }
  practice("Elites beaten per training run", "Full games only, excluding errors", "elites_beaten_per_run", 2);
  practice("Entropy in fights", "Includes card picks in combat", "fight_entropy", 2);
  practice("Entropy outside fights", "Map, rewards and other choices", "outside_entropy", 2);
  practice("Value error", "Mean squared error against the credit target", "value_loss", 4);
  practice("Choices per second", "Includes time spent learning", "moves_per_second", 0);
} else {
  if (last && cards) {
    const d = 100 * (last.win_rate - cards.win_rate);
    tile("Test fights won", pct(last.win_rate), `${d < 0 ? "−" : "+"}${Math.abs(d).toFixed(1)} points vs. playing random cards`, true);
    tile("HP left after a win", last.hp_when_won.toFixed(1), `Random cards: ${cards.hp_when_won.toFixed(1)} of 80`);
  }
  tile("Moves played", compact(D.moves), "While training");

  const refs = [cards && {name: "Random cards", y: cards.win_rate}, random && {name: "Random moves", y: random.win_rate}].filter(Boolean);
  chart("Test fights won", "Fights it never trains on, playing its favorite move", net.map(t => ({x: t.minutes, y: t.win_rate})), whole, refs, 0, 1);
  chart("HP left after a win", "Same test fights, out of 80", net.map(t => ({x: t.minutes, y: t.hp_when_won})), x => x.toFixed(0),
    cards ? [{name: "Random cards", y: cards.hp_when_won}] : [], 0, 80);
  chart("Practice fights won", "Lower than the tests, because it still tries things here", D.log.map(r => ({x: r.minutes, y: r.win_rate})), whole, [], 0, 1);
  chart("How unsure it is", "Entropy. It should fall slowly, not drop straight to 0", D.log.map(r => ({x: r.minutes, y: r.entropy})), x => x.toFixed(2), [], 0, 1.6);

  if (last && cards) {
    $("tablenote").textContent = "Latest test, hardest groups first. Each group is a small sample, so expect a few points of noise.";
    table("groups", ["Enemy group", "Random cards", "Network", "Change"], Object.keys(last.groups).sort((a, b) => last.groups[a] - last.groups[b]).map(g => {
      const d = 100 * (last.groups[g] - cards.groups[g]);
      return [g.toLowerCase().replaceAll("_", " "), whole(cards.groups[g], true), whole(last.groups[g], true), (Math.abs(d) < 0.5 ? "" : d < 0 ? "−" : "+") + Math.abs(d).toFixed(0)]; }));
  }
  table("tests", ["Player", "Trained for", "Moves", "Won", "HP left after a win", "Average reward"],
    D.tests.map(t => [t.player, span(t.minutes * 60), compact(t.moves), pct(t.win_rate), t.hp_when_won.toFixed(1), t.reward.toFixed(2)]));
}
</script>
</html>
"""
