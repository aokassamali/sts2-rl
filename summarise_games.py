"""Summarise a gzipped Ironclad recording as JSON and a standalone HTML page."""
import argparse
from collections import Counter, defaultdict
import gzip
from html import escape
from itertools import chain, pairwise
import json
from pathlib import Path


ACTS = (1, 2, 3)
MIN_SAMPLE = 20
STAGES = {1: ("Before the boss", "At the boss"), 2: ("Before the boss", "At the boss"),
          3: ("Before the boss", "First final boss", "Second final boss", "Won")}


def ratio(count, total):
    return count / total if total else None


def card_name(card):
    return card.partition(" (")[0].removesuffix("+")


def games(lines):
    """Keep only non-combat decisions and fight results until the corresponding game line."""
    pending = {}
    finished = set()
    for line in lines:
        seed, kind = line["seed"], line["type"]
        if seed in finished:
            raise ValueError(f"Extra line after the end of {seed}")
        if kind == "decision" and (line.get("in_fight") or line["kind"] == "fight"):
            continue
        decisions, fights = pending.setdefault(seed, ([], []))
        if kind == "decision":
            decisions.append(line)
        elif kind == "fight":
            fights.append(line)
        elif kind == "game":
            finished.add(seed)
            del pending[seed]
            yield line, decisions, fights
        else:
            raise ValueError(f"Unknown line type {kind!r}")
    if pending:
        raise ValueError(f"Missing game line for {next(iter(pending))}")


class Offers:
    """Count a named item at most once per choice, even when several copies are legal."""
    def __init__(self):
        self.offered = Counter()
        self.taken = Counter()

    def add(self, items, picked):
        self.offered.update(set(items) - {None})
        if items[picked] is not None:
            self.taken[items[picked]] += 1

    def rows(self):
        return {key: dict(taken=self.taken[key], offered=n, rate=self.taken[key] / n)
                for key, n in sorted(self.offered.items())}


class Choices:
    def __init__(self):
        self.cards = Offers()
        self.rewards = Counter()
        self.purchases = Offers()
        self.removals = Offers()
        self.relics = Offers()
        self.rests = defaultdict(Counter)
        self.upgrades = Offers()
        self.events = defaultdict(Counter)

    def record(self, decision):
        kind = decision["kind"]
        options, picked = decision["options"], decision["picked"]
        if not 0 <= picked < len(options):
            raise ValueError(f"Invalid pick for {decision['seed']}")
        text = options[picked]["text"]
        if kind == "card_reward":
            cards = [card_name(o["card"]) if "card" in o else None for o in options]
            self.cards.add(cards, picked)
            self.rewards["Take" if cards[picked] else text] += 1
        elif kind == "shop" and len(options) > 1:
            purchases, removals = [], []
            for option in options:
                card = card_name(option["card"]) if "card" in option else None
                item = card or option.get("potion") or option.get("relic")
                purchases.append(item if option["text"].startswith("Buy ") else None)
                removals.append(card if option["text"].startswith("Remove ") else None)
            self.purchases.add(purchases, picked)
            self.removals.add(removals, picked)
        elif kind == "rest":
            upgrades = [card_name(o["card"]) if o["text"].startswith("Upgrade ") else None for o in options]
            self.upgrades.add(upgrades, picked)
            action = "upgrade" if upgrades[picked] else "rest" if text == "Rest" else "other"
            self.rests[decision["act"]][action] += 1
        elif kind == "event":
            self.events[decision["event"]][text] += 1

        if kind != "shop":
            relics = [o.get("relic") for o in options]
            available = set(relics) - {None}
            if len(available) > 1 or (available and any(o["text"] == "Skip" for o in options)):
                self.relics.add(relics, picked)

    def summary(self):
        rewards = self.rewards.total() - self.rewards["Reroll"]
        takes, skips, sacrifices = (self.rewards[key] for key in ("Take", "Skip", "Sacrifice"))
        rests = []
        for act in ACTS:
            counts = self.rests[act]
            for action in ("rest", "upgrade", "other"):
                rests.append(dict(act=act, action=action, count=counts[action], choices=counts.total(),
                                  share=ratio(counts[action], counts.total())))
        events = {}
        for event, decisions in self.events.items():
            top = max(decisions.values())
            events[event] = dict(choices=decisions.total(), picks=dict(decisions),
                                 most_picked=sorted(k for k, n in decisions.items() if n == top),
                                 count=top, share=top / decisions.total())
        return dict(card_rewards=dict(rewards=rewards, rerolls=self.rewards["Reroll"],
                                      taken=takes, take_rate=ratio(takes, rewards),
                                      skipped=skips, skip_rate=ratio(skips, rewards),
                                      sacrificed=sacrifices, sacrifice_rate=ratio(sacrifices, rewards)),
                    cards=self.cards.rows(), shop=dict(purchases=self.purchases.rows(), removals=self.removals.rows()),
                    relic_choices=self.relics.rows(), rest_sites=rests, upgrades=self.upgrades.rows(), events=events)


def removal_counts(decisions, game):
    """Count purchases and selected cards that disappear without a replacement."""
    shop = other = 0
    selected = Counter()
    for decision, following in pairwise(chain(decisions, [game])):
        kind = decision["kind"]
        option = decision["options"][decision["picked"]]
        if kind == "shop":
            shop += option["text"].startswith("Remove ")
        if kind not in ("event", "card_pick") or "deck" not in decision or "deck" not in following:
            selected.clear()
            continue
        if "card" in option:
            selected[card_name(option["card"])] += 1
        selected.update(map(card_name, option.get("cards", [])))
        before = Counter(map(card_name, decision["deck"]))
        after = Counter(map(card_name, following["deck"]))
        if after < before:
            other += ((before - after) & selected).total()
        if kind != "card_pick" or following.get("kind") != kind or after != before:
            selected.clear()
    return shop, shop + other


class Decks:
    def __init__(self):
        self.games = self.upgrades = self.removals = self.shop_removals = 0
        self.decks = Counter()
        self.copies = Counter()

    def add(self, game, decisions):
        cards = game["deck"]
        shop_removals, removals = removal_counts(decisions, game)
        self.games += 1
        self.upgrades += sum(c.endswith("+") for c in cards)
        self.shop_removals += shop_removals
        self.removals += removals
        copies = Counter(map(card_name, cards))
        self.decks.update(copies.keys())
        self.copies.update(copies)

    def summary(self, names):
        n = self.games
        cards = {c: dict(decks=self.decks[c], share=ratio(self.decks[c], n),
                         copies=self.copies[c], average_copies=ratio(self.copies[c], n)) for c in names}
        return dict(games=n, total_cards=self.copies.total(), average_size=ratio(self.copies.total(), n),
                    upgraded=self.upgrades, average_upgraded=ratio(self.upgrades, n),
                    removals=self.removals, average_removals=ratio(self.removals, n),
                    shop_removals=self.shop_removals, average_shop_removals=ratio(self.shop_removals, n), cards=cards)


def win_stats(n, wins):
    return dict(games=n, wins=wins, losses=n - wins, win_rate=ratio(wins, n))


def fight_stats(counts):
    n = counts["fights"]
    return dict(fights=n, games=counts["games"], turns=counts["turns"], average_turns=ratio(counts["turns"], n),
                hp_lost=counts["hp"], average_hp_lost=ratio(counts["hp"], n),
                long_fights=counts["long"], long_share=ratio(counts["long"], n))


def summarise(lines):
    choices = Choices()
    wins, losses = Decks(), Decks()
    endings, killers, floors, floor_wins = Counter(), Counter(), Counter(), Counter()
    held, held_wins = Counter(), Counter()
    elite_games, elite_wins = Counter(), Counter()
    combat = defaultdict(Counter)
    fight_games = 0
    uses, users = Counter(), Counter()
    potion_games = 0

    for game, decisions, fights in games(lines):
        won, act, floor = game["won"], game["act"], game["floor"]
        relics = set(game["relics"])
        for decision in decisions:
            choices.record(decision)
            relics.update(decision.get("relics", []))
        group = wins if won else losses
        group.add(game, decisions)
        held.update(relics)
        if won:
            held_wins.update(relics)
        elif game.get("killed_by"):
            killers[game["killed_by"]] += 1
        if "potions_used" in game:
            potion_games += 1
            uses.update(game["potions_used"])
            users.update(game["potions_used"].keys())

        bosses, elites = Counter(), Counter()
        fight_games += bool(fights)
        seen = set()
        for fight in fights:
            a, kind = fight["act"], fight["kind"]
            if kind == "boss":
                bosses[a] += 1
            elif kind == "elite":
                elites[a] += 1
            key = a, kind
            totals = combat[key]
            totals["games"] += key not in seen
            seen.add(key)
            totals["fights"] += 1
            totals["turns"] += fight["turns"]
            totals["hp"] += fight["hp_before"] - fight["hp_after"]
            totals["long"] += fight["turns"] > 15
        for a in bosses:
            key = a, min(elites[a], 3)
            elite_games[key] += 1
            elite_wins[key] += won

        stage = "Won" if won else STAGES[act][bosses[act]]
        endings[act, stage] += 1
        floors[act, floor] += 1
        floor_wins[act, floor] += won

    n = wins.games + losses.games
    total_floors = sum(f * count for (_, f), count in floors.items())
    all_fights = Counter()
    for counts in combat.values():
        all_fights.update(counts)
    all_fights["games"] = fight_games
    names = sorted(wins.decks.keys() | losses.decks.keys())
    return dict(
        **win_stats(n, wins.games), total_floors=total_floors, average_last_floor=ratio(total_floors, n),
        endings=[dict(act=a, stage=s, games=endings[a, s], share=ratio(endings[a, s], n))
                 for a in ACTS for s in STAGES[a]],
        floors=[dict(act=a, floor=f, **win_stats(count, floor_wins[a, f])) for (a, f), count in sorted(floors.items())],
        killers={k: dict(deaths=count, share=count / losses.games) for k, count in killers.items()},
        **choices.summary(),
        decks=dict(wins=wins.summary(names), losses=losses.summary(names)),
        relics={r: win_stats(count, held_wins[r]) for r, count in held.items()},
        elites=[dict(act=a, elites="3+" if k == 3 else str(k), **win_stats(elite_games[a, k], elite_wins[a, k]))
                for a in ACTS for k in range(4)],
        fights=[dict(act=a, kind=kind, **fight_stats(combat[a, kind]))
                for a in ACTS for kind in ("normal", "elite", "boss")],
        fight_totals=fight_stats(all_fights),
        potion_games=potion_games,
        potions={p: dict(uses=count, games=users[p], share=users[p] / potion_games) for p, count in uses.items()},
    )


def counts(n, total):
    return f"{n:,} / {total:,}"


def decimal(value, places=2):
    return "—" if value is None else f"{value:,.{places}f}"


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def rate(value):
    if value is None:
        return "—"
    return (f'<span class="rate"><span class="track" aria-hidden="true"><i style="width:{value:.4%}"></i></span>'
            f'<span>{percent(value)}</span></span>')


def row(label, *cells, sample):
    small = ' class="small"' if sample < MIN_SAMPLE else ""
    values = "".join(f"<td>{cell}</td>" for cell in cells)
    return f'<tr{small}><th scope="row">{escape(label)}</th>{values}</tr>'


def table(headers, rows, style=""):
    headings = "".join(f'<th scope="col">{header}</th>' for header in headers)
    body = "".join(rows)
    if not body:
        return '<p class="empty">No observations in this recording.</p>'
    return f'<table class="{style}"><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table>'


def pair(left, right):
    return f'<div class="pair"><div>{left}</div><div>{right}</div></div>'


def ranked(items, by, sample, limit=10):
    def order(pair):
        name, data = pair
        return data[sample] < MIN_SAMPLE, -data[by], -data[sample], name
    return sorted(items.items(), key=order)[:limit]


def offer_table(title, items, action="Taken"):
    rows = [row(name, counts(v["taken"], v["offered"]), rate(v["rate"]), sample=v["offered"])
            for name, v in items]
    return table([title, f"{action} / offered", "Rate"], rows)


def ending_tables(data):
    stages = table(["Act and stage", "Games / all", "Share"], [
        row(f'{v["act"]} · {v["stage"]}', counts(v["games"], data["games"]), rate(v["share"]), sample=v["games"])
        for v in data["endings"]])
    deaths = table(["Cause of death", "Deaths / losses", "Share"], [
        row(k, counts(v["deaths"], data["losses"]), rate(v["share"]), sample=v["deaths"])
        for k, v in ranked(data["killers"], "deaths", "deaths")])
    return pair(stages, deaths)


def card_tables(data):
    totals = data["card_rewards"]
    n = totals["rewards"]
    rows = [row("Took a card", counts(totals["taken"], n), rate(totals["take_rate"]), sample=n),
            row("Skipped the whole reward", counts(totals["skipped"], n), rate(totals["skip_rate"]), sample=n)]
    if totals["sacrificed"]:
        rows.append(row("Sacrificed the reward", counts(totals["sacrificed"], n),
                        rate(totals["sacrifice_rate"]), sample=n))
    html = table(["Reward choice", "Times / rewards", "Share"], rows)
    cards = [(k, v) for k, v in data["cards"].items() if v["offered"] >= MIN_SAMPLE]
    if cards:
        cards.sort(key=lambda p: (-p[1]["rate"], -p[1]["offered"], p[0]))
        html += pair("<h3>Most taken</h3>" + offer_table("Card", cards[:25]),
                     "<h3>Least taken</h3>" + offer_table("Card", reversed(cards[-25:])))
    else:
        html += f'<p class="empty">None of the {len(data["cards"])} cards reached {MIN_SAMPLE} offers.</p>'
    purchases, removals = (ranked(data["shop"][key], "taken", "offered")
                           for key in ("purchases", "removals"))
    html += "<h3>At the shop</h3><p>Each item counts once per shop decision where the player could afford it.</p>"
    return html + pair(offer_table("Purchase", purchases, "Bought"), offer_table("Removal", removals, "Removed"))


def deck_tables(data):
    groups = [data["decks"][key] for key in ("wins", "losses")]
    headings = [f'Winning decks ({groups[0]["games"]:,})', f'Losing decks ({groups[1]["games"]:,})']

    def cell(group, contents):
        small = ' class="small"' if group["games"] < MIN_SAMPLE else ""
        return f'<div{small}>{contents if group["games"] else "—"}</div>'

    rows = []
    for label, total, mean in [("Deck size", "total_cards", "average_size"),
                               ("Upgraded cards", "upgraded", "average_upgraded"),
                               ("Recorded removals", "removals", "average_removals")]:
        values = [cell(g, f'<span class="total">{counts(g[total], g["games"])}</span>{decimal(g[mean])}')
                  for g in groups]
        rows.append(row(label, *values, sample=data["games"]))
    html = table(["Average per game", *headings], rows, "compare")
    html += ('<p class="note">A removal counts when bought at a shop or when a selected card '
             'leaves the deck without a replacement.</p>')
    html += ("<h3>Most common cards</h3><p>Each share counts decks with at least one copy, "
             "and each average includes decks with no copies.</p>")

    frequency = {card: sum(g["cards"][card]["decks"] for g in groups) for card in groups[0]["cards"]}

    labels = '<span class="copies"><span>Decks</span><span>Share</span><span>Avg. copies</span></span>'
    rows = []
    for name in sorted(frequency, key=lambda c: (-frequency[c], c))[:25]:
        values = []
        for group in groups:
            c = group["cards"][name]
            values.append(cell(group, f'<span class="copies"><span>{counts(c["decks"], group["games"])}</span>'
                               f'{rate(c["share"])}<span>{decimal(c["average_copies"])}</span></span>'))
        rows.append(row(name, *values, sample=frequency[name]))
    return html + table(["Card", *(h + labels for h in headings)], rows, "compare")


def relic_tables(data):
    relics = [(k, v) for k, v in ranked(data["relics"], "games", "games", None) if v["games"] >= MIN_SAMPLE]
    if relics:
        rows = [row(k, counts(v["wins"], v["games"]), rate(v["win_rate"]), counts(data["wins"], data["games"]),
                    rate(data["win_rate"]), sample=v["games"]) for k, v in relics]
        html = table(["Relic (20+ games)", "Wins / games with it", "With relic", "All wins / games", "Overall"], rows)
    else:
        html = f'<p class="empty">No relic appeared in {MIN_SAMPLE} games.</p>'
    html += ("<h3>Relic choices</h3><p>These offers let the player choose between relics or skip a relic "
             "outside the shop.</p>")
    choices = ranked(data["relic_choices"], "offered", "offered", None)
    if len(choices) <= 10:
        return html + offer_table("Relic", choices)
    return html + pair(offer_table("Relic", choices[::2]), offer_table("Relic", choices[1::2]))


def rest_tables(data):
    rows = [row(f'{r["act"]} · {r["action"].capitalize()}', counts(r["count"], r["choices"]), rate(r["share"]),
                sample=r["choices"]) for r in data["rest_sites"]]
    upgrades = ranked({k: v for k, v in data["upgrades"].items() if v["taken"]}, "taken", "offered")
    return pair(table(["Act and action", "Picks / choices", "Share"], rows),
                offer_table("Card", upgrades, "Upgraded"))


def elite_tables(data):
    tables = []
    for act in ACTS:
        rows = [row(r["elites"], counts(r["wins"], r["games"]), rate(r["win_rate"]), sample=r["games"])
                for r in data["elites"] if r["act"] == act]
        tables.append(table([f"Act {act} elites", "Wins / games", "Win rate"], rows))
    return '<div class="trio">' + "".join(tables) + "</div>"


def fight_table(data):
    rows = []
    for r in [*data["fights"], data["fight_totals"]]:
        label = f'{r["act"]} · {r["kind"].capitalize()}' if "act" in r else "All fights"
        rows.append(row(label, r["games"], r["fights"], decimal(r["average_turns"]), decimal(r["average_hp_lost"]),
                        counts(r["long_fights"], r["fights"]), rate(r["long_share"]), sample=r["games"]))
    return table(["Act and fight", "Games", "Fights", "Avg. turns", "Avg. HP lost", "Over 15 turns / fights", "Share"],
                 rows, "fights")


def last_tables(data):
    html = ""
    if data["potion_games"]:
        html = "<h3>Most used potions</h3><p>Uses count each drink, and the share counts games with at least one use.</p>"
        rows = [row(k, v["uses"], counts(v["games"], data["potion_games"]), rate(v["share"]), sample=v["games"])
                for k, v in ranked(data["potions"], "uses", "games")]
        html += table(["Potion", "Uses", "Games / recorded", "Share"], rows)
    html += ("<h3>Most common events</h3><p>Each event decision counts once, including repeat choices "
             "at the same event.</p>")
    rows = []
    for event, info in ranked(data["events"], "choices", "choices"):
        top = info["most_picked"]
        choice = "<br>".join(map(escape, top))
        if len(top) > 1:
            choice += " (tie)"
        rows.append(row(event, choice, counts(info["count"], info["choices"]), rate(info["share"]),
                        sample=info["choices"]))
    return html + table(["Event", "Most frequent pick", "Picks / choices", "Share"], rows, "events")


CSS = """
* { box-sizing: border-box }
:root { --ink:#182b2b; --muted:#626f70; --line:#d5ddda; --accent:#107466; --paper:#fcfcfa }
body { margin:0; color:var(--ink); background:var(--paper);
       font:15px/1.5 system-ui,sans-serif; font-variant-numeric:tabular-nums }
main { width:min(860px,94%); margin:auto; padding:34px 0 68px }
header { border-top:4px solid var(--accent); padding:17px 0 4px }
.kicker { color:var(--accent); font-weight:720; font-size:12px; text-transform:uppercase;
          letter-spacing:.14em; display:flex; justify-content:space-between }
h1,h2 { font:normal 44px/1.08 Georgia,serif; letter-spacing:-.032em; margin:20px 0 10px }
h2 { font-size:30px; margin:0 0 7px; display:flex; gap:15px; align-items:baseline }
h2 span { color:var(--accent); font:650 13px system-ui,sans-serif; letter-spacing:.05em }
h3 { font-size:17px; margin:24px 0 5px; font-weight:650 }
p { margin:0 0 17px; color:#455758; text-wrap:pretty }
section { border-top:1px solid #a4b5b1; padding-top:23px; margin-top:35px }
dl { display:grid; grid-template-columns:1fr 1fr 1.45fr 1.1fr; margin:24px 0 12px;
     padding:18px 0; border-block:1px solid var(--line) }
dl div { padding-left:22px; border-left:1px solid var(--line) }
dl div:first-child { padding-left:0; border:0 }
dt { font-size:13px; font-weight:600; color:var(--muted) }
dd { font-size:34px; line-height:1.3; margin:0; font-weight:580; letter-spacing:-.04em }
dd small { font-size:13px; font-weight:450; letter-spacing:0; padding-left:8px; color:var(--muted); white-space:nowrap }
.note,.empty { color:var(--muted); font-size:13px; margin-bottom:0 }
.empty { background:#f0f3ef; border-left:2px solid #bdcbc6; padding:11px 14px; margin:12px 0 0 }
.pair,.trio { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:30px; align-items:start }
.trio { grid-template-columns:repeat(3,minmax(0,1fr)); gap:20px }
table { width:100%; border-collapse:collapse; font-size:14px; line-height:1.32; text-align:right; --bar:92px }
th,td { padding:8px 7px; vertical-align:middle; border-bottom:1px solid var(--line) }
th { font-weight:500 }
thead th { font-size:12px; font-weight:650; border-color:#a4b5b1 }
th:first-child { padding-left:0; text-align:left; overflow-wrap:anywhere }
tr>:last-child { padding-right:0 }
td { white-space:nowrap }
tbody tr:hover { background:#eef3f0 }
.small { color:var(--muted) }
.rate { display:inline-flex; align-items:center; justify-content:flex-end; gap:8px; white-space:nowrap }
.rate>span:last-child { min-width:7ch; text-align:right }
.track { display:block; width:var(--bar); height:4px; background:#e2e8e5; border-radius:3px }
.track i { display:block; background:var(--accent); height:100%; border-radius:3px }
.pair table { --bar:62px }
.trio table { --bar:42px }
.compare { table-layout:fixed; --bar:55px }
.compare th:first-child { width:26% }
.compare tr>:nth-child(3) { border-left:1px solid var(--line); padding-left:14px }
.compare tr>:nth-child(2) { padding-right:14px }
.copies { display:grid; grid-template-columns:1fr auto .9fr; align-items:center; gap:8px }
.copies>span:first-child { text-align:left }
thead .copies { margin-top:7px; grid-template-columns:1fr 1fr 1fr; font-weight:450 }
.total { margin-right:20px; font-size:13px }
.events tr>:nth-child(2) { text-align:left; white-space:normal; overflow-wrap:anywhere; width:35% }
.fights tbody tr:nth-child(3n) > * { border-bottom-color:#a4b5b1 }
.fights tbody tr:last-child > * { font-weight:650 }
@media screen and (max-width:800px) {
 .pair,.trio { grid-template-columns:1fr; gap:15px }
 dl { grid-template-columns:repeat(2,1fr); row-gap:16px }
 dl div:nth-child(3) { border:none; padding:0 }
 section { overflow-x:auto }
 .compare { min-width:740px }
 h1 { font-size:36px }
}
@media print {
 @page { margin:14mm 13mm }
 * { -webkit-print-color-adjust:exact; print-color-adjust:exact }
 body { background:white; font-size:10pt }
 main { width:100%; padding:0 }
 dd { font-size:21pt }
 dl div { padding-left:13px }
 table { font-size:9pt; --bar:52px }
 thead th { font-size:8pt }
 .trio table,.compare { --bar:30px }
 .pair table { --bar:44px }
 .pair,.trio { gap:14px }
 th,td { padding:5px 4px }
 .copies { gap:4px }
 h1 { font-size:26pt }
 h2 { font-size:19pt }
 h3 { font-size:12pt; margin-top:13px }
 section { padding-top:13px; margin-top:19px }
 h2,h3,p,thead { break-after:avoid }
 tr,dl,header,.trio,.fights { break-inside:avoid }
}
"""


def render(data):
    sections = [
        ("Where games end",
         "The first table groups all games by their last stage, and the second lists the ten most common causes of death.",
         ending_tables),
        ("Cards it takes",
         "The rankings compare take rates for cards offered at least 20 times as rewards, combining upgraded and plain copies.",
         card_tables),
        ("Decks",
         "The averages compare final deck size, upgraded cards and removals in winning and losing games.",
         deck_tables),
        ("Relics", "Seen in, not caused by: games that last longer collect more relics.", relic_tables),
        ("Rest sites",
         "The tables show how the network spends its rest site choices in each act and which cards it upgrades most.",
         rest_tables),
        ("Elites",
         "Each act groups games by elites fought, excluding early deaths before the boss at the end of that act’s map.",
         elite_tables),
        ("Fights",
         "Each row shows average turns and net health lost per fight, including healing, and counts fights over 15 turns.",
         fight_table),
        ("Potions and events", "", last_tables),
    ]
    content = []
    for number, (title, sentence, body) in enumerate(sections, 1):
        intro = f"<p>{sentence}</p>" if sentence else ""
        content.append(f'<section><h2><span>{number:02d}</span>{title}</h2>{intro}{body(data)}</section>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What the network picks · Ironclad</title><style>{CSS}</style></head>
<body><main><header>
<div class="kicker"><span>Ironclad</span><span>Ascension 10 · Three acts</span></div>
<h1>What the network picks</h1>
<p>The network chose its highest-scoring move at every decision in these games.</p>
<dl>
<div><dt>Games</dt><dd>{data["games"]:,}</dd></div>
<div><dt>Wins</dt><dd>{data["wins"]:,}</dd></div>
<div><dt>Win rate</dt><dd>{percent(data["win_rate"])}<small>{counts(data["wins"], data["games"])}</small></dd></div>
<div><dt>Average last floor</dt><dd>{decimal(data["average_last_floor"], 1)}</dd></div>
</dl>
<p class="note">Grey rows have fewer than 20 games or offers. Each bar runs from 0 to 100%.</p>
</header>
{"".join(content)}
</main></body></html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    with gzip.open(args.recording, "rt", encoding="utf-8") as stream:
        data = summarise(map(json.loads, stream))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True,
                                                    allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "summary.html").write_text(render(data), encoding="utf-8")


if __name__ == "__main__":
    main()
