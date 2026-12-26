"""Translate a RunSim decision into a recording. picked indexes the legal options, starting at zero."""
import re

from sts2rl.agents.baseline import menu_offsets


ROOMS = {
    "?": "Unknown room", "monster": "Monster room", "elite": "Elite room", "boss": "Boss room",
    "rest_site": "Rest site", "shop": "Shop", "treasure": "Treasure room", "ancient": "Ancient",
}
NAMES = {
    "ASCENDERS_BANE": "Ascender's Bane", "FTL": "FTL", "DebuffStrong": "Strong Debuff",
    "FAKE_MERCHANT_MONSTER": "Fake Merchant", "WELCOME_TO_WONGOS": "Welcome to Wongo's",
    "SOLDIERS_STEW": "Soldier's Stew", "SETTING_1": "Fight for a potion",
    "SETTING_2": "Fight for two upgrades", "SETTING_3": "Fight for a relic",
}


def name(key):
    family, _, word = key.rpartition(".")
    if family == "POWER":
        word = word.removesuffix("_POWER")
    if word in NAMES:
        return NAMES[word]
    word = re.sub(r"^(STRIKE|DEFEND)_(IRONCLAD|SILENT|REGENT|NECROBINDER|DEFECT)$", r"\1", word)
    word = re.sub(r"^(\w+_SLIME)_([SM])$", lambda m: ("SMALL_" if m[2] == "S" else "MEDIUM_") + m[1], word)
    word = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", word).replace("_", " ").title()
    return re.sub(r"\b(Neow|Pael|Wongo|Vakuu)s\b", r"\1's", word)


def room_name(room):
    return ROOMS.get(room.lower(), name(room))


def distinguish(labels, index, positions):
    """Disambiguate identical targets or routes in their left-to-right order."""
    label = labels[index]
    matching = sorted(p for p, value in zip(positions, labels) if value == label)
    if len(matching) == 1:
        return label
    rank = matching.index(positions[index])
    if rank == 0:
        where = "left"
    elif rank == len(matching) - 1:
        where = "right"
    elif len(matching) == 3:
        where = "middle"
    else:
        ordinal = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh")[rank]
        where = f"{ordinal} from left"
    return f"{label} ({where})"


def event_text(button, relic, potion, cards):
    key, items = button["key"], button["items"]
    if "GiveRelic" in items:
        return f"Trade {name(items['GiveRelic'])} for {relic}"
    if key.startswith("POTION_") and potion:
        return f"Trade {potion} for an upgraded {name(key.removeprefix('POTION_'))}"
    if key in ("POTION", "RELIC") and key.title() in items:
        return f"Give {name(items[key.title()])}"
    if key == "LIFT" and "PotionId" in items:
        return f"Lift (discard {name(items['PotionId'])})"
    if key.startswith("HOLD_ON_"):
        return "Hold on"
    title = name(key)
    if relic and title == relic:
        return f"Take {relic}"
    details = [item for item in [relic, potion, *cards] if item and item != title]
    return f"{title} ({', '.join(details)})" if details else title


class Recorder:
    def __init__(self, sim):
        self.sim = sim
        vocabs = sim.card_vocab | sim.enemy_vocab | sim.run_vocab
        self.names = {kind: {i: name(key) for key, i in vocabs[kind].items() if i >= 2}
                      for kind in ("card", "enemy", "intent", "power", "event", "relic", "potion", "enchantment")}
        self.choices = list(sim.run_vocab["choice"])
        self.types = {i: key for key, i in sim.card_vocab["type"].items()}
        self.kinds = list(sim.run_vocab["option_kind"])
        self.rooms = [None] + [ROOMS[key] for key in list(sim.run_vocab["room_type"])[1:]]

    def names_of(self, kind, ids):
        return [self.names[kind][i] for i in ids if i]

    def card(self, card, upgraded):
        return self.names["card"][card] + ("+" if upgraded else "")

    def deck(self, cards):
        return [self.card(card, upgraded) for card, upgraded in cards]

    def powers(self, ids, amounts):
        return [dict(name=self.names["power"][key], amount=int(amount))
                for key, amount in zip(ids.tolist(), amounts.tolist()) if key]

    def enemies(self, obs, row):
        data = obs.enemies
        enemies = []
        for i, key in enumerate(data["enemy_ids"][row].tolist()):
            if not key:
                continue
            hp, max_hp, block = map(int, data["enemy_stats"][row, i].tolist())
            intents = []
            for j, intent in enumerate(data["intent_ids"][row, i].tolist()):
                if not intent:
                    continue
                item = dict(name=self.names["intent"][intent])
                hits = int(data["intent_hits"][row, i, j])
                if hits:
                    item.update(damage=int(data["intent_damage"][row, i, j]), hits=hits)
                intents.append(item)
            powers = self.powers(data["power_ids"][row, i], data["power_amounts"][row, i])
            enemies.append(dict(name=self.names["enemy"][key], hp=hp, max_hp=max_hp, block=block,
                                powers=powers, intents=intents))
        return enemies

    def decision(self, obs, row, seed, number, fighting, picked, chances, value):
        run = obs.run
        details = self.sim.details[row]
        view = details["view"]
        hp, max_hp, block, energy, _, gold, turn, _, act, floor = self.sim.player_stats[row].tolist()
        kind = self.choices[int(run["choice"][row])]
        potions = run["potion_ids"][row].tolist()
        result = dict(type="decision", seed=seed, decision=number, act=act, floor=floor,
                      hp=hp, max_hp=max_hp, gold=gold, kind=kind, in_fight=fighting,
                      room=room_name(view["room"]),
                      deck=self.deck(view["deck"]), relics=self.names_of("relic", run["relic_ids"][row].tolist()),
                      potions=self.names_of("potion", potions), value=value)
        event = int(run["event"][row])
        if event:
            result["event"] = self.names["event"][event]
        if kind == "card_pick" and details["source"]:
            result["source"] = name(details["source"])

        cards = []
        hand = []
        for i, key in enumerate(obs.cards[0][row].tolist()):
            if not key:
                break
            cost, upgraded, playable = obs.cards[3][row, i].tolist()
            card = self.card(key, upgraded)
            enchant = int(run["card_enchants"][row, i])
            if enchant:
                card += f" ({self.names['enchantment'][enchant]})"
            cards.append(card)
            if obs.zone[row, i] == 1:
                hand.append(dict(name=card, type=self.types[int(obs.cards[1][row, i])],
                                 cost=view["costs"][i] or int(cost), playable=bool(playable)))
        if fighting:
            draw, discard, exhaust = map(int, obs.copies[row].sum(1).tolist())
            result.update(hand=hand, energy=energy, block=block, turn=turn,
                          powers=self.powers(obs.player[1][row, 0], obs.player[2][row, 0]),
                          piles=dict(draw=draw, discard=discard, exhaust=exhaust), enemies=self.enemies(obs, row))

        moves = obs.moves[2][row].nonzero().flatten().tolist()
        result["options"] = self.options(obs, row, moves, chances, kind, cards, potions, result.get("enemies", []))
        result["picked"] = moves.index(picked)
        return result

    def options(self, obs, row, moves, chances, kind, cards, potions, enemies):
        run = obs.run
        room, option = menu_offsets(obs)
        potion = room - len(potions)
        targets = [enemy["name"] for enemy in enemies]
        if kind == "map":
            rooms = [self.rooms[key] for key in run["room_types"][row].tolist() if key]
            columns = self.sim.details[row]["columns"]
        options = []
        for move in moves:
            pos = int(obs.moves[0][row, move])
            target = int(obs.moves[1][row, move])
            item = dict(chance=chances[move])
            if pos == 0:
                text = {"fight": "End turn", "shop": "Leave shop"}.get(kind, "Skip")
                if kind == "card_pick" and obs.picked[row].any():
                    text = "Finish selection"
            elif pos <= len(cards):
                card = item["card"] = cards[pos - 1]
                if obs.zone[row, pos - 1] == 1:
                    item["hand_index"] = pos - 1
                if kind == "fight":
                    text = card
                elif kind == "shop":
                    verb = "Remove" if obs.zone[row, pos - 1] == 3 else "Buy"
                    text = f"{verb} {card}"
                    item["price"] = int(run["card_prices"][row, pos - 1])
                else:
                    verb = {"rest": "Upgrade", "card_reward": "Take", "card_pick": "Choose"}[kind]
                    text = f"{verb} {card}"
            elif pos < room:
                item["potion"] = self.names["potion"][potions[pos - potion]]
                text = f"Use {item['potion']}"
            elif pos < option:
                item["room"] = rooms[pos - room]
                text = distinguish(rooms, pos - room, columns)
            else:
                text = self.menu_option(item, kind, obs, row, pos - option, cards)
            if target:
                index = target - obs.cards[0].shape[1] - 1
                item["target"] = index
                text += " on " + distinguish(targets, index, range(len(targets)))
            item["text"] = text
            options.append(item)
        return options

    def menu_option(self, item, kind, obs, row, col, cards):
        run = obs.run
        option = self.kinds[int(run["option_kinds"][row, col])]
        for key in ("relic", "potion"):
            code = int(run[f"option_{key}s"][row, col])
            if code:
                item[key] = self.names[key][code]
        for field in ("price", "gold", "hp", "max_hp"):
            key = "prices" if field == "price" else field
            value = int(run[f"option_{key}"][row, col])
            if value:
                item[field] = value
        if option in ("relic", "potion"):
            return ("Buy " if kind == "shop" else "Take ") + item[option]
        if option in ("event_option", "card_bundle"):
            bundle = [c for c, group in zip(cards, run["bundle"][row].tolist()) if group == col + 1]
            if bundle:
                item["cards"] = bundle
            if option == "card_bundle":
                return "Take " + ", ".join(bundle)
            button = self.sim.details[row]["buttons"][str(col)]
            return event_text(button, item.get("relic"), item.get("potion"), bundle)
        if option == "reward_alternative":
            return name(self.sim.details[row]["buttons"][str(col)]["key"])
        return {"heal": "Rest", "card_removal": "Remove a card"}.get(option, name(option))

    def fight(self, seed, data):
        enemies = self.names_of("enemy", data["enemies"])
        result = dict(type="fight", seed=seed, act=data["act"], floor=data["floor"], enemies=enemies,
                      kind={"Monster": "normal", "Elite": "elite", "Boss": "boss"}[data["kind"]],
                      hp_before=data["hp_before"], hp_after=data["hp_after"], turns=data["turns"], won=data["won"])
        if data["boss"]:
            result["boss"] = name(data["boss"].removesuffix("_BOSS"))
        return result

    def game(self, result, final, bosses, killed_by):
        path = [room_name(final["path"].get(str(n), "UnknownRoom")) for n in range(1, result.floor + 1)]
        return dict(type="game", seed=result.seed, won=result.outcome == 1, floor=result.floor, act=result.act,
                    path=path, hp=result.hp, max_hp=result.max_hp, gold=final["gold"],
                    killed_by=killed_by, decisions=result.decisions, deck=self.deck(final["deck"]),
                    relics=self.names_of("relic", final["relics"]), potions=self.names_of("potion", final["potions"]),
                    bosses=bosses)
