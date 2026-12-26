"""Build a standalone, step-by-step replay of one full Ironclad recording."""
import argparse
from collections import Counter
import gzip
from itertools import groupby, pairwise
import json
from pathlib import Path


def read_game(path, seed=None):
    steps, fights, game = [], [], None
    explicit = seed is not None
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if seed is None:
                seed = row["seed"]
            if seed != row["seed"]:
                if not explicit:
                    raise ValueError("Multiple games in the recording. Select one with --seed.")
                continue
            if game is not None:
                raise ValueError(f"Extra line after game {seed}")
            if row["type"] == "decision":
                options, picked = row["options"], row["picked"]
                if not 0 <= picked < len(options) or not options[picked].get("text", "").strip():
                    raise ValueError(f"Missing picked option at decision {row['decision']}")
                row["picked_text"] = options[picked]["text"]
                steps.append(row)
            elif row["type"] == "fight":
                fights.append(row)
            elif row["type"] == "game":
                game = row
    if game is None:
        raise ValueError(f"No completed game for {seed}" if seed else "Empty recording")
    if not steps or len(steps) != game["decisions"] or any(d["decision"] != i for i, d in enumerate(steps, 1)):
        raise ValueError(f"Replay requires a full recording of {seed} with every decision. Use --detail full.")
    return steps, fights, game


def route(steps, fights, game):
    rooms = {i: room for i, room in enumerate(game.get("path", []), 1)}
    starts, events, acts = {}, {}, {}
    for i, step in enumerate(steps):
        floor = step["floor"]
        starts.setdefault(floor, i)
        acts[floor] = step["act"]
        if step["kind"] != "map":
            rooms.setdefault(floor, step["room"])
        if "event" in step:
            events.setdefault(floor, step["event"])
    for fight in fights:
        rooms.setdefault(fight["floor"], {"normal": "Monster room", "elite": "Elite room",
                                         "boss": "Boss room"}[fight["kind"]])
    floors = []
    next_index = len(steps)
    for n in range(game["floor"], 0, -1):
        next_index = starts.get(n, next_index)
        room = rooms.get(n, "Unknown room")
        act = acts.get(n)
        if act is None:
            after = steps[next_index] if next_index < len(steps) else game
            if next_index and steps[next_index - 1]["act"] == after["act"]:
                act = after["act"]
        floors.append(dict(floor=n, room=room, title=events.get(n, room), index=next_index,
                           act=act, automatic=n not in starts))
    return floors[::-1]


def inventory_changes(before, after):
    changes = []
    for key in ("deck", "relics"):
        old, new = Counter(before[key]), Counter(after[key])
        gained, lost = new - old, old - new
        if key == "deck":
            for card in gained:
                if card.endswith("+") and lost[card[:-1]]:
                    n = min(gained[card], lost[card[:-1]])
                    changes.append(["Upgraded", card, n])
                    gained[card] -= n
                    lost[card[:-1]] -= n
        for action, items in (("Removed" if key == "deck" else "Lost", lost), ("Gained", gained)):
            changes.extend([action, item, n] for item, n in items.items() if n)
    return changes


def position(step):
    enemies = [(e["name"], e["hp"], e["max_hp"], e["block"], e["powers"]) for e in step["enemies"]]
    return (step["floor"], step["hp"], step["max_hp"], step["gold"], step["powers"], enemies,
            step["potions"], step["deck"], step["relics"])


def quiet_turns(steps):
    """Keep both ends of a run of fully defended turns with no lasting change to either side."""
    def turn(i):
        step = steps[i]
        return (step["floor"], step["turn"]) if step["in_fight"] else None

    spans = {}
    run = []
    for key, indexes in groupby(range(len(steps)), turn):
        indexes = list(indexes)
        start, end = indexes[0], indexes[-1]
        last = steps[end]
        if key and last["picked_text"] == "End turn" and end + 1 < len(steps) and turn(end + 1) == (key[0], key[1] + 1):
            damage = sum(intent.get("damage", 0) * intent.get("hits", 1)
                         for enemy in last["enemies"] for intent in enemy["intents"])
            state = position(steps[start])
            if (damage <= last["block"] and position(steps[end + 1]) == state
                    and all(steps[i]["kind"] == "fight" and position(steps[i]) == state for i in indexes)):
                run.append(start)
                continue
        if len(run) >= 4:
            spans[run[1]] = dict(resume=run[-1], turns=len(run) - 2)
        run.clear()
    return spans


def replay(path, seed=None):
    steps, fights, game = read_game(path, seed)
    changes = {}
    for i, (before, after) in enumerate(pairwise([*steps, game]), 1):
        if delta := inventory_changes(before, after):
            changes[i] = delta
    totals = dict(floors=game["floor"], fights=len(fights), turns=sum(f["turns"] for f in fights),
                  elites=sum(f["kind"] == "elite" and f["won"] for f in fights))
    return dict(game=game, steps=steps, totals=totals, floors=route(steps, fights, game),
                changes=changes, skips=quiet_turns(steps))


def render(data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ironclad · Ascension 10 · Run replay</title>
<style>{STYLE}</style>
</head>
<body>
<div id="stage">
  <header id="status"></header>
  <main>
    <section id="scene" aria-label="Position"></section>
    <section id="network" class="panel" aria-label="What the network thought"></section>
    <aside id="inventory" class="panel" aria-label="Inventory"></aside>
  </main>
  <section id="timeline" aria-label="Run timeline">
    <div class="axis" id="floorLabel">Path</div><nav id="path" aria-label="Jump to floor"></nav>
    <div class="axis">Value</div><div id="chart" aria-label="Expected reward across the game"></div>
  </section>
  <footer>
    <div class="transport">
      <button id="first" aria-label="First step" title="First step">|◀</button>
      <button id="back" aria-label="Back" title="Back (left arrow)">◀</button>
      <button id="play" title="Play or pause (space)">▶ Play</button>
      <button id="forward" aria-label="Forward" title="Forward (right arrow)">▶</button>
      <button id="last" aria-label="Last" title="End of game">▶|</button>
    </div>
    <label class="speed"><select id="speed" aria-label="Playback speed">
      <option value="1">1×</option><option value="2">2×</option>
      <option value="4">4×</option><option value="8">8×</option>
    </select></label>
    <label class="scrub"><span id="stepNumber"></span>
      <input id="slider" aria-label="Decision" type="range" min="0" value="0">
    </label>
    <button id="nextFloor">Next floor</button><button id="nextFight">Next fight</button>
    <label class="skip"><input id="quiet" type="checkbox"><span>Skip quiet turns</span></label>
  </footer>
</div>
<script id="replay-data" type="application/json">{payload}</script>
<script>(() => {{
{SCRIPT}
}})();</script>
</body></html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--seed")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        data = replay(args.recording, args.seed)
    except (ValueError, KeyError) as error:
        parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(data), encoding="utf-8")


SCRIPT = r"""

"use strict";
const el = id => document.getElementById(id);
const {steps, game, floors, totals, changes, skips} = JSON.parse(el("replay-data").textContent);
const length = steps.length;
const symbols = {"Monster room":"×", "Elite room":"◆", "Boss room":"♛", "Rest Site":"+",
                 "Rest site":"+", "Shop":"$", "Event":"?", "Treasure room":"▣", "Ancient":"?", "Map":"↗"};
const kinds = {event:"Event", shop:"Shop", rest:"Rest site", treasure:"Relic choice", card_reward:"Card reward",
               map:"Map", other_reward:"Reward", card_pick:"Card selection"};
const fights = steps.flatMap((s,i) => s.in_fight && (!steps[i-1]?.in_fight || s.floor !== steps[i-1].floor) ? [i] : []);
let index = 0, automatic = null, playing = false, revealed = true, timer, skipped = 0;
const escape = s => String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;")
                             .replaceAll('"',"&quot;").replaceAll("'","&#39;");
const percent = v => v > 0 && v < .001 ? "&lt;0.1%" : (100*v).toFixed(1)+"%";
const bar = v => `<span class="bar"><i style="width:${Math.max(0, Math.min(100,100*v))}%"></i></span>`;
const hp = s => s.hp == null ? "—" : `${s.hp} <span>/ ${s.max_hp}</span>`;
const pad = n => String(n).padStart(2,"0");
const symbol = room => symbols[room] || "·";
const list = (items, fn) => items.map(fn).join("");
const chosen = i => revealed && steps[index]?.picked === i;

function header(s, room) {
  const potion = revealed && s.options?.[s.picked]?.potion;
  const potions = list(s.potions || [], p => `<span class="${p === potion && s.in_fight ? "gold" : ""}">${escape(p)}</span>`);
  el("status").innerHTML = `
    <div class="identity"><b>Ironclad</b><span>Ascension 10</span></div>
    <div class="location"><span>Act <b>${s.act ?? "—"}</b></span><em></em><span>Floor <b>${s.floor}</b></span></div>
    <div class="room"><span>${symbol(room)}</span>${escape(room)}</div>
    <div class="life"><div><span>Health</span><b>${hp(s)}</b></div>${bar(s.max_hp ? s.hp/s.max_hp : 0)}</div>
    <div class="coins"><span>Gold</span><b>${s.gold ?? "—"}</b></div>
    <div class="potions"><span>Potions</span><div>${potions || (s.potions ? "Empty" : "—")}</div></div>`;
}

function inventory(s) {
  const recent = [...(changes[index] || []), ...(changes[index-1] || []), ...(changes[index-2] || [])];
  const changed = new Set(recent.map(item => item[1]));
  const cards = new Map();
  for (const card of s.deck) cards.set(card, (cards.get(card) || 0) + 1);
  const compact = cards.size + s.relics.length > 17;
  const entries = (label, items, n) => {
    const two = items.length > 8 || (compact && items.length > 5);
    const rows = list(items, ([name, count]) =>
      `<div class="item ${changed.has(name) ? "fresh" : ""}"><small>${count}</small><span>${escape(name)}</span></div>`);
    return `<section><h3>${label}<b>${n}</b></h3><div class="items ${two ? "two" : ""}">${rows}</div></section>`;
  };
  const notices = list(recent, ([action, name, n]) =>
    `<div class="${["Lost","Removed"].includes(action) ? "loss" : ""}">
      ${action} <b>${escape(name)}${n > 1 ? ` × ${n}` : ""}</b></div>`);
  const pane = el("inventory");
  pane.innerHTML = `<div class="bag ${compact ? "compact" : ""}">
      ${entries("Relics",s.relics.map((r,i) => [r,pad(i+1)]),s.relics.length)}
      ${entries("Deck",[...cards].map(([c,n]) => [c,"×"+n]),s.deck.length)}
    </div>${notices ? `<div class="notices">${notices}</div>` : ""}`;
}

function network(s) {
  const ranked = s.options.map((o,i) => ({...o,i})).sort((a,b) => b.chance-a.chance).slice(0,5);
  const rows = list(ranked, o => `
    <div class="rank ${chosen(o.i) ? "selected" : ""}">
      <div><span>${escape(o.text)}</span><strong>${percent(o.chance)}</strong></div>
      ${bar(o.chance)}
    </div>`);
  el("network").innerHTML = `
    <div class="prediction">
      <h2>What the network thought</h2>
      <div class="caption">Top ${ranked.length} of ${s.options.length} ${s.options.length === 1 ? "option" : "options"}</div>
      <div class="ranks">${rows}</div>
    </div>
    <div class="value"><div>Expected reward from here</div><strong>${s.value.toFixed(3)}</strong></div>`;
}

function pick(s) {
  return `<div class="pick ${revealed ? "show" : ""}">
    <span>${revealed ? "✓  Picked" : "Choosing"}</span>
    <strong>${revealed ? escape(s.picked_text) : "···"}</strong>
    ${skipped ? `<small>${skipped} quiet turns skipped</small>` : ""}
  </div>`;
}

function details(o) {
  const number = v => v > 0 ? "+"+v : v;
  return [o.price && `${o.price} gold`,o.gold && `${number(o.gold)} gold`,o.hp && `${number(o.hp)} HP`,
          o.max_hp && `${number(o.max_hp)} max HP`].filter(Boolean).join(" · ");
}

function menu(s) {
  const n = s.options.length;
  const kind = kinds[s.kind] || s.kind.replaceAll("_"," ");
  const title = s.event || s.source || ({map:"Choose a route",shop:"Merchant",rest:"Campfire",
                 treasure:"Treasure room",card_reward:"Choose a card",card_pick:"Choose a card"})[s.kind] || s.room;
  const large = n > 9;
  const rows = list(s.options, (o,i) => `
    <div class="option ${chosen(i) ? "selected" : ""}">
      <span class="check">${chosen(i) ? "✓" : o.room ? symbol(o.room) : ""}</span>
      <span class="name">${escape(o.text)}</span><small>${details(o)}</small>
      ${bar(o.chance)}<strong>${percent(o.chance)}</strong>
    </div>`);
  return `<div class="menu ${n <= 5 ? "spacious" : ""} ${n >= 20 ? "dense" : ""}">
    <div class="menuHead"><div><div class="caption">${escape(kind)}</div><h1>${escape(title)}</h1></div>
      <span>${n} ${n === 1 ? "choice" : "choices"}</span></div>
    <div class="options ${large ? "columns" : ""}">${rows}</div>
  </div>${pick(s)}`;
}

function chips(powers) {
  return list(powers, p => `<span class="chip">${escape(p.name)} <b>${p.amount}</b></span>`);
}

function enemy(e, target) {
  const intent = list(e.intents, t => `<span class="${t.damage != null ? "attack" : ""}">${escape(t.name)}${
    t.damage != null ? " "+t.damage+(t.hits>1 ? " × "+t.hits : "") : ""}</span>`);
  return `<article class="enemy ${target ? "selected" : ""}">
    <h2>${target ? '<span class="crosshair">◎ </span>' : ""}${escape(e.name)}</h2>
    <div class="hp"><b>${hp(e)}</b><span>Block <b>${e.block}</b></span></div>${bar(e.hp/e.max_hp)}
    <div class="intent">${intent || "—"}</div><div class="chips">${chips(e.powers)}</div>
  </article>`;
}

function combat(s) {
  const action = revealed ? s.options[s.picked] : {};
  const enemies = list(s.enemies,(e,i) => enemy(e,i===action.target));
  const hand = list(s.hand,(c,i) => {
    const active = i === action.hand_index;
    const type = c.type || "Card";
    return `<div class="card ${escape(type)} ${active ? "selected" : ""} ${c.playable ? "" : "dim"}">
      <div><b>${escape(c.cost)}</b><span>${escape(type)}</span>${active ? "<i>✓</i>" : ""}</div>
      <strong>${escape(c.name)}</strong></div>`;
  });
  const piles = list(Object.entries(s.piles), ([key,n]) => `<span>${escape(key)} <b>${n}</b></span>`);
  const source = s.kind === "card_pick" ? `<span class="source">${escape(s.source || "Card selection")}</span>` : "";
  return `<div class="combat">
    <div class="turn"><h1>Turn ${s.turn}</h1>${source}<div class="piles">${piles}</div></div>
    <div class="foes ${s.enemies.length >= 3 ? "many" : ""}">${enemies}</div>
    <div class="player">
      <div class="energy">Energy <b>${s.energy}</b></div>
      <div class="block">Block <b>${s.block}</b></div><div class="chips">${chips(s.powers)}</div>
    </div>
    <div class="hand ${s.hand.length > 5 ? "double" : ""}">${hand || '<span class="empty">Empty hand</span>'}</div>
  </div>${pick(s)}`;
}

function result() {
  const stats = [["Floors",totals.floors],["Fights",totals.fights],["Elites beaten",totals.elites],["Turns",totals.turns]];
  el("scene").innerHTML = `<div class="outcome">
    <div class="caption">Act ${game.act} · Floor ${game.floor}</div>
    <h1>Run ${game.won ? "won" : "lost"}</h1>
    ${game.won ? "" : `<div class="reason">Killed by <b>${escape(game.killed_by || "—")}</b></div>`}
    <div class="totals">${list(stats, ([label,n]) => `<div><strong>${n}</strong><span>${label}</span></div>`)}</div>
  </div>`;
  el("network").innerHTML = `<div class="recap"><h2>Run details</h2>
    <div class="caption">Seed</div><b>${escape(game.seed)}</b>
    <div class="caption">Decisions</div><b>${length}</b>
    <div class="caption">Bosses met</div>${list(game.bosses || [], name => `<div>${escape(name)}</div>`)}</div>`;
  header(game,"Run complete");
  inventory(game);
}

function stopover(floor) {
  const following = steps[index] || game;
  header({floor:floor.floor, act:floor.act},floor.room);
  el("scene").innerHTML = `<div class="outcome">
    <div class="caption">Floor ${floor.floor}</div><h1>${escape(floor.title)}</h1>
    <div class="reason">No decision on this floor</div></div>`;
  el("network").innerHTML = `<div class="recap"><h2>Automatic room</h2>
    <div class="caption">${index < length ? "Next decision" : "End of run"}</div>Floor ${following.floor}</div>`;
  el("inventory").innerHTML = "";
}

const low = Math.min(...steps.map(s => s.value)), high = Math.max(...steps.map(s => s.value));
const x = i => 5 + 1190*i/Math.max(1,length-1);
const y = v => high === low ? 20 : 34 - (v-low)*28/(high-low);

function timeline() {
  el("slider").max = length-1;
  const points = steps.map((s,i) => `${x(i).toFixed(2)},${y(s.value).toFixed(2)}`).join(" ");
  el("chart").innerHTML = `<svg viewBox="0 0 1200 40" preserveAspectRatio="none">
    <polyline points="${points}" stroke="var(--mint)" stroke-width="1.6" fill="none"/>
    <g id="cursor"><line y1="0" y2="40" stroke="var(--gold)"/><circle r="4.5" fill="var(--gold)"/></g>
  </svg>`;
  el("chart").onclick = e => {
    const box = el("chart").getBoundingClientRect();
    seek(Math.round(((e.clientX-box.left)/box.width*1200-5)/1190*(length-1)));
  };
  el("path").innerHTML = list(floors, f => {
    const label = `Floor ${f.floor} · ${f.title}${f.automatic ? " · No decision" : ""}`;
    return `<button data-floor="${f.floor}" title="${escape(label)}" aria-label="${escape(label)}">${symbol(f.room)}</button>`;
  });
  for (const button of el("path").children) button.onclick = () => visit(floors[+button.dataset.floor-1]);
}

function markers(current) {
  for (const button of el("path").children) {
    const floor = +button.dataset.floor;
    button.className = floor === current ? "here" : floor < current ? "passed" : "";
    button.setAttribute("aria-current",floor === current ? "step" : "false");
  }
  const at = Math.min(index,length-1);
  el("cursor").setAttribute("transform",`translate(${x(at)},0)`);
  el("cursor").lastElementChild.setAttribute("cy", y(steps[at].value));
  el("cursor").style.display = automatic ? "none" : "";
  el("slider").value = at;
  el("stepNumber").textContent = automatic ? "Automatic" : index === length ? "End" : `${index+1} / ${length}`;
  el("first").disabled = el("back").disabled = index === 0 && !automatic;
  el("forward").disabled = el("last").disabled = index === length && !automatic;
  el("nextFloor").disabled = current >= floors.length;
  el("nextFight").disabled = nextFight() === undefined;
  el("play").textContent = playing ? "Ⅱ Pause" : index === length && !automatic ? "↺ Replay" : "▶ Play";
  el("play").setAttribute("aria-pressed",String(playing));
}

function render() {
  if (automatic) stopover(automatic);
  else if (index === length) result();
  else {
    const s = steps[index];
    header(s,s.room);
    el("scene").innerHTML = s.in_fight ? combat(s) : menu(s);
    network(s);
    inventory(s);
    const row = el("scene").querySelector(".option.selected");
    if (row && row.parentElement.scrollHeight > row.parentElement.clientHeight)
      row.scrollIntoView({block:"nearest"});
  }
  markers((automatic || steps[index] || game).floor);
}

function seek(i, room=null) {
  clearTimeout(timer);
  playing = false;
  revealed = true;
  skipped = 0;
  automatic = room;
  index = Math.min(length,Math.max(0,i));
  render();
}

function visit(floor) {
  if (floor) seek(floor.index, floor.automatic ? floor : null);
}

function nextFight() {
  return fights.find(i => i > index || (automatic && i === index));
}

function schedule() {
  clearTimeout(timer);
  const delay = steps[index].in_fight ? 1050 : 1700;
  timer = setTimeout(advance,delay / Number(el("speed").value));
}

function advance() {
  if (!revealed) {
    revealed = true;
  } else {
    index++;
    if (index === length) return seek(length);
    const span = el("quiet").checked && skips[index];
    skipped = span ? span.turns : 0;
    if (span) index = span.resume;
    revealed = false;
  }
  render();
  schedule();
}

function toggle() {
  if (playing) return seek(index);
  if (automatic && index === length) return seek(length);
  if (index === length) index = 0;
  automatic = null;
  playing = true;
  revealed = false;
  render();
  schedule();
}

function scale() {
  const factor = Math.min(window.innerWidth/1280, window.innerHeight/720);
  el("stage").style.transform = `translate(-50%,-50%) scale(${factor})`;
}

el("first").onclick = () => seek(0);
el("last").onclick = () => seek(length);
el("back").onclick = () => seek(index-1);
el("forward").onclick = () => seek(automatic ? index : index+1);
el("play").onclick = toggle;
el("slider").oninput = e => seek(Number(e.target.value));
el("speed").onchange = () => { el("speed").blur(); if (playing) schedule(); };
el("nextFloor").onclick = () => visit(floors[(automatic || steps[index] || game).floor]);
el("nextFight").onclick = () => {
  const i = nextFight();
  if (i !== undefined) seek(i);
};
document.addEventListener("keydown", e => {
  if (e.ctrlKey || e.altKey || e.metaKey || e.target === el("speed")) return;
  if (e.key === "ArrowLeft") el("back").click();
  else if (e.key === "ArrowRight") el("forward").click();
  else if (e.code === "Space" || e.key === " ") {
    if (!e.repeat) toggle();
  } else return;
  e.preventDefault();
});
window.addEventListener("resize", scale);
scale();
timeline();
render();
"""


STYLE = r"""
* { box-sizing:border-box; scrollbar-width:thin; scrollbar-color:#49586a transparent }
:root {
  color-scheme:dark; --ink:#f2f3ef; --sub:#aab9c9; --line:#303c4b; --panel:#171f2a;
  --gold:#ffce78; --mint:#71d9c1; --red:#f58b80; --blue:#9ccafa;
  --serif:Georgia,"DejaVu Serif",serif; --nums:ui-monospace,"DejaVu Sans Mono",monospace;
}
body { background:#080c12; margin:0; overflow:hidden; color:var(--ink);
       font:15px/1.25 system-ui,sans-serif; font-variant-numeric:tabular-nums }
#stage {
  width:1280px; height:720px; position:absolute; top:50%; left:50%; transform-origin:center;
  padding:0 16px 10px; display:grid; gap:10px; grid-template-rows:62px minmax(0,1fr) 78px 50px;
  background:radial-gradient(ellipse at 25% 40%,#1c2734 0%,#101721 53%,#0f151e 100%);
}
h1,h2,h3 { margin:0; font-weight:600 }
h1 { font:normal 32px/1.08 var(--serif); letter-spacing:-.025em }
h2 { font-size:16px }
.caption,.axis,h3,.identity span,.coins span,.potions>span,.life>div>span,.pick>span {
  font-size:12px; line-height:1.2; font-weight:650; text-transform:uppercase;
  letter-spacing:.095em; color:var(--sub);
}
.bar { display:block; height:5px; border-radius:5px; background:#354151; overflow:hidden }
.bar i { display:block; height:100%; background:var(--mint); border-radius:inherit }
.selected .bar i { background:var(--gold) }
.gold { color:var(--gold) }

#status { display:grid; grid-template-columns:156px 180px 172px 186px 78px minmax(0,1fr);
          gap:24px; align-items:center; border-bottom:1px solid var(--line); padding:0 6px }
.identity { padding-left:13px; border-left:3px solid var(--gold); line-height:1; display:grid; gap:4px }
.identity b { font:normal 22px/1 var(--serif) }
.identity span { color:var(--gold); font-size:11px; letter-spacing:.14em }
.location,.room { display:flex; align-items:center; gap:14px; font-size:16px; color:var(--sub) }
.location b { font-size:21px; font-weight:600; margin-left:2px; color:var(--ink) }
.location em { width:1px; height:20px; background:#415061 }
.room { color:var(--ink); gap:10px; font-weight:520 }
.room span { color:var(--gold); font:normal 21px var(--nums) }
.life>div,.hp { display:flex; justify-content:space-between; align-items:baseline }
.life b { font-size:17px }
.life b span,.hp b span { color:var(--sub); font-weight:450 }
.life .bar { height:7px; margin-top:6px }
.life .bar i,.enemy .bar i { background:#ed8378 }
.coins { display:grid; gap:2px }
.coins b { color:var(--gold); font-size:18px; font-weight:620 }
.potions { padding-left:19px; border-left:1px solid var(--line); font-size:14px; color:var(--sub) }
.potions div { margin-top:3px; max-height:35px; overflow:auto }
.potions div span { color:var(--ink) }
.potions div .gold { color:var(--gold); font-weight:650 }
.potions div span+span:before { content:" · "; color:var(--sub) }

main { display:grid; gap:12px; grid-template-columns:minmax(0,1fr) 268px 294px; grid-template-rows:100% }
#scene,.panel { min-height:0; overflow:hidden; border:1px solid var(--line); border-radius:13px;
                background:var(--panel); box-shadow:0 5px 15px #080d1320 }
#scene { display:grid; grid-template-rows:minmax(0,1fr) 52px;
         background:linear-gradient(135deg,#1b2634 0%,#131c28 78%) }
.pick { border-top:1px solid var(--line); background:#131b25; display:flex; align-items:center;
        gap:16px; padding:0 18px; overflow:auto }
.pick>span { flex:none; min-width:85px; text-align:center; padding:6px; border-radius:5px; background:#273140 }
.pick strong { font-size:18px; font-weight:570 }
.pick.show { background:linear-gradient(90deg,#373028,#26272b); border-color:#62523b }
.pick.show>span { color:#2f271b; background:var(--gold); letter-spacing:.06em }
.pick.show strong { color:#ffe1a7 }
.pick small { margin-left:auto; flex:none; color:var(--sub) }

#network { display:grid; grid-template-rows:minmax(0,1fr) 82px }
.prediction { padding:18px 15px 10px; display:flex; flex-direction:column; min-height:0 }
.prediction h2 { font-size:16px; letter-spacing:-.025em; margin-bottom:8px }
.prediction .caption { font-size:11px }
.ranks { overflow:auto; margin-top:6px }
.rank { padding:8px 0; font-size:14px }
.rank>div { display:flex; gap:8px; align-items:baseline; justify-content:space-between; line-height:1.17 }
.rank strong { flex:none; font-size:13px; font-weight:600; text-align:right }
.rank .bar { margin-top:6px }
.rank.selected { color:var(--gold); font-weight:650 }
.value { padding:11px 16px; border-top:1px solid #324a4e; background:linear-gradient(100deg,#192f34,#1b2933) }
.value div { color:#b6cfce; font-size:14px }
.value strong { font:500 29px/1.4 var(--nums); color:var(--mint); letter-spacing:-.04em }

#inventory { display:flex; flex-direction:column }
.bag { flex:1; min-height:0; overflow:auto; padding:16px 13px }
.bag h3 { display:flex; align-items:center; gap:9px; color:#d3ddea; margin-bottom:10px }
.bag h3 b { padding:2px 7px; color:var(--sub); font:600 12px var(--nums); border-radius:5px;
            background:#2b394a; letter-spacing:0 }
.bag section+section { border-top:1px solid var(--line); margin-top:16px; padding-top:16px }
.items { display:grid; gap:6px 9px; grid-template-columns:minmax(0,1fr) }
.items.two { grid-template-columns:repeat(2,minmax(0,1fr)) }
.item { font-size:15px; display:flex; gap:6px; align-items:baseline; overflow-wrap:anywhere }
.item small { font:12px var(--nums); color:var(--sub); flex:none; min-width:17px }
.bag section:first-child small { color:#c6ad84 }
.item.fresh { color:var(--mint); font-weight:650; background:#20383d; border-radius:3px }
.bag.compact { padding:10px 11px }
.compact section+section { margin-top:8px; padding-top:8px }
.compact h3 { margin-bottom:5px }
.compact .items { gap:3px 8px }
.compact:not(:last-child) .items { row-gap:1px }
.compact .item,.two .item { font-size:13px; line-height:1.15; gap:3px }
.compact small,.two small { font-size:11px; min-width:16px }
.notices { color:var(--mint); padding:6px 12px; background:#182f33; font-size:13px; line-height:1.25;
           max-height:80px; overflow:auto; border-top:1px solid #304b51 }
.notices .loss { color:var(--red) }
.notices b { font-weight:620 }

.menu { display:flex; min-height:0; flex-direction:column; gap:12px; padding:16px }
.menuHead { display:flex; align-items:end; justify-content:space-between; gap:14px }
.menuHead .caption,.outcome .caption { color:var(--mint); margin-bottom:5px }
.menuHead span { color:var(--sub); font-size:14px; white-space:nowrap }
.menuHead h1 { font-size:25px }
.options { display:grid; gap:5px 9px; overflow:auto; align-content:start }
.option { position:relative; display:flex; align-items:center; gap:9px; padding:6px 10px;
          background:#222e3c; border:1px solid #324153; border-radius:7px; font-size:15px }
.option .check { width:16px; flex:none; color:var(--sub); font-size:16px; text-align:center }
.option .name { flex:1; overflow-wrap:anywhere; font-weight:520 }
.option small { color:var(--sub); white-space:nowrap }
.option strong { min-width:62px; font-weight:550; font-size:14px; text-align:right }
.option .bar { width:120px }
.option.selected { background:#38312a; border-color:var(--gold); color:var(--gold) }
.selected .check,.selected small { color:var(--gold) }
.spacious { justify-content:center; gap:22px; padding:24px 26px }
.spacious .menuHead h1 { font-size:34px }
.spacious .options { gap:9px }
.spacious .option { min-height:50px; padding:10px 14px; font-size:17px }
.spacious .option .check { font-size:19px }
.spacious .option strong { font-size:16px; min-width:72px }
.spacious .bar { height:6px; width:116px }
.columns { grid-template-columns:repeat(2,minmax(0,1fr)) }
.columns .option { padding:6px 7px 9px; gap:4px; font-size:13px; line-height:1.1 }
.columns .option .check { width:12px; font-size:12px }
.columns .option small { font-size:11px }
.columns .option .bar { position:absolute; height:3px; width:auto; inset:auto 6px 2px }
.columns .option strong { font-size:12px; min-width:48px }
.dense { padding:9px 12px; gap:8px }
.dense .menuHead h1 { font-size:21px }
.dense .options { row-gap:3px }
.dense .columns .option { padding:2px 5px 5px; border-radius:4px }
.dense .option .bar { bottom:1px; height:2px }

.combat { padding:12px 14px 14px; display:grid; gap:10px; grid-template-rows:30px minmax(0,1fr) auto 134px }
.turn,.piles,.player,.chips,.intent,.hand,.foes,.card>div { display:flex; align-items:center }
.turn,.piles { gap:15px }
.turn h1 { font:590 21px system-ui,sans-serif; white-space:nowrap }
.piles { margin-left:auto; text-transform:capitalize; color:var(--sub); font-size:14px; flex-shrink:0 }
.piles b { font-size:16px; color:var(--ink); font-weight:610; margin-left:2px }
.source { color:var(--mint); font-size:14px }
.foes { gap:9px; align-items:stretch; justify-content:center }
.enemy { min-width:0; flex:1; padding:8px 13px; background:linear-gradient(150deg,#2a2c36,#202835);
         border:1px solid #49414a; border-radius:10px; overflow:auto; display:flex; flex-direction:column;
         justify-content:safe center; gap:6px }
.enemy>* { flex:none }
.enemy.selected { border-color:var(--gold); background:linear-gradient(150deg,#37312e,#242a33) }
.enemy h2 { font:normal 20px/1.1 var(--serif); letter-spacing:-.02em }
.crosshair { color:var(--gold); font-family:system-ui,sans-serif }
.hp { color:var(--sub); font-size:14px }
.hp b { color:var(--ink); font-weight:600 }
.hp span b { color:var(--blue) }
.enemy .bar { background:#493a41; height:6px }
.intent { flex-wrap:wrap; gap:5px 14px; font-size:16px; font-weight:600; color:#c5c0ed }
.intent .attack { color:#ffafa3 }
.chips { flex-wrap:wrap; gap:4px; min-width:0 }
.chips:empty { display:none }
.chip { font-size:12px; padding:3px 6px; line-height:1.1; border-radius:5px; background:#334051; color:#d5e0ea }
.chip b { color:white; font-weight:660 }
.many { gap:6px }
.many .enemy { gap:6px; padding:8px }
.many .enemy h2 { font:600 15px/1.12 system-ui,sans-serif }
.many .hp,.many .chip { font-size:12px }
.many .intent { font-size:14px }
.player { gap:10px; min-height:48px; max-height:87px; padding:8px 0; border-block:1px solid #354153 }
.player>.chips { max-height:70px; overflow:auto }
.energy,.block { display:flex; align-items:center; gap:7px; font-size:14px; font-weight:570; flex:none }
.energy { color:var(--gold); margin-right:4px }
.block { color:var(--blue); margin-right:4px }
.player>div>b { font-size:21px; font-weight:600 }
.hand { flex-wrap:wrap; justify-content:center; align-content:stretch; gap:7px }
.card {
  --accent:#c4d2de; --shade:#2e3b4d; overflow:auto;
  height:100%; flex:0 1 calc((100% - 28px)/5); min-width:0; display:flex; flex-direction:column;
  gap:7px; padding:10px; border-radius:10px; border:1px solid #ffffff26; border-top:3px solid var(--accent);
  background:linear-gradient(155deg,var(--shade),#222b38 115%); box-shadow:0 4px 7px #0d131b50;
}
.card.Attack { --shade:#583338; --accent:#ff9f8d }
.card.Skill { --shade:#244260; --accent:#94c9ff }
.card.Power { --shade:#40345f; --accent:#c9adff }
.card.Status { --shade:#4d4931; --accent:#e1d193 }
.card.Curse { --shade:#383542; --accent:#b7b3ce }
.card>div { gap:6px; color:var(--accent); font-size:11px; font-weight:650; text-transform:uppercase }
.card b { display:grid; place-items:center; flex:none; width:25px; height:25px; border-radius:50%;
          background:#14192199; color:#fff; font:600 16px system-ui,sans-serif }
.card strong { margin:auto 0; overflow-wrap:anywhere; font:550 16px/1.18 system-ui,sans-serif }
.card.dim strong { color:#c4cbd7 }
.card.selected { outline:2px solid var(--gold); outline-offset:-2px; border-color:var(--gold);
                 box-shadow:0 0 14px #ffce7820 }
.card.selected strong { color:#ffe0a4 }
.card i { margin-left:auto; font-size:14px; font-style:normal; color:var(--gold) }
.double { gap:6px }
.double .card { height:64px; flex-basis:calc((100% - 24px)/5); padding:3px 7px;
                border-radius:7px; border-top-width:2px; gap:1px }
.double .card b { width:19px; height:19px; font-size:13px }
.double .card strong { font-size:14px; line-height:1.06 }
.empty { color:var(--sub) }

.outcome { grid-row:1 / -1; align-self:center; text-align:center; padding:26px }
.outcome h1 { font-size:58px; color:var(--gold); margin:14px auto }
.reason { font-size:20px; color:var(--sub) }
.reason b { color:var(--ink) }
.totals { margin-top:48px; padding:18px 0; display:grid; grid-template-columns:repeat(4,1fr);
          border-block:1px solid #445060 }
.totals strong { display:block; font-size:31px; font-weight:540 }
.totals span { color:var(--sub) }
.recap { padding:22px 16px; font-size:17px; line-height:1.6; overflow-wrap:anywhere }
.recap h2 { font-size:20px }
.recap .caption { margin:22px 0 6px; color:var(--mint) }

#timeline { display:grid; grid-template-columns:65px minmax(0,1fr); align-items:center;
            grid-template-rows:29px 1fr; gap:4px; padding-top:3px }
.axis { padding-left:4px; font-size:11px; color:var(--sub) }
#path { height:100%; display:flex; gap:3px }
button,select { font:560 14px/1.2 system-ui,sans-serif; cursor:pointer; padding:0 13px;
                border:1px solid #3a4756; border-radius:7px; height:36px; background:#202b38; color:var(--ink) }
button:hover:enabled,select:hover { background:#304154; border-color:#6a7e91 }
button:focus-visible,select:focus-visible,input:focus-visible { outline:2px solid var(--gold); outline-offset:1px }
button:disabled { color:#758293; cursor:default; background:#161f2a }
#path button { height:100%; min-width:0; max-width:36px; flex:1; background:#192330; color:#889aaf;
               border:1px solid #293545; padding:0; border-radius:5px; font:600 16px/1 system-ui,sans-serif }
#path .passed { background:#22333f; color:#a7d4d3 }
#path .here,#path button:hover { color:#21242a; background:var(--gold); border-color:var(--gold) }
#chart { height:100%; cursor:pointer; background:linear-gradient(#72d5c000,#72d5c008); border-bottom:1px solid #294041 }
#chart svg { display:block; width:100%; height:100% }
footer,.transport,.scrub,.skip { display:flex; align-items:center }
footer { gap:10px; padding:0 2px }
.transport { gap:5px }
.transport button { width:39px; padding:0 }
#play { width:94px; background:var(--gold); border-color:var(--gold); color:#28231c; font-weight:700 }
#play:hover { background:#ffdd9e }
select { padding:0 7px; font-weight:600 }
.scrub { flex:1; margin:0 6px; gap:12px }
#stepNumber { flex:none; min-width:89px; font:14px var(--nums); text-align:center; color:#d2dce8 }
input { accent-color:var(--gold); cursor:pointer; margin:0 }
#slider { min-width:0; flex:1; height:5px }
.skip { font-size:14px; margin:0 4px 0 6px; gap:7px; cursor:pointer }
#quiet { width:16px; height:16px }
"""


if __name__ == "__main__":
    main()
