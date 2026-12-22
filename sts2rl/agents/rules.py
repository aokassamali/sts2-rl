"""Simple Act 1 rules. Menus map legal move numbers to card IDs or option names."""
from dataclasses import dataclass


STRIKE = "CARD.STRIKE_IRONCLAD"


@dataclass(frozen=True)
class Rules:
    heal_below: float = 0.50
    potion_below: float = 0.30
    min_score: float = 0.02
    seek_elites: bool = False
    random_events: bool = False
    random_neow: bool = False
    first_upgrade: bool = False
    buy_any: bool = False

    def potion(self, hp, turn, elite_or_boss, targets):
        """Targets map potion moves to enemy HP, or zero for untargeted potions."""
        use = turn <= 1 if elite_or_boss else hp < self.potion_below
        if use:
            return max(targets, key=targets.get, default=None)

    def choose(self, kind, menu, hp, scores, rng, bought_card=False):
        def first(label):
            return next((i for i, name in menu.items() if name == label), None)

        if kind == "map":
            order = ["boss", "ancient", "treasure", "rest_site", "?", "shop", "monster"]
            order.insert(0 if self.seek_elites else len(order), "elite")
            return min(menu, key=lambda i: order.index(menu[i]))

        if kind in ("neow", "event"):
            randomize = self.random_neow if kind == "neow" else self.random_events
            return rng.choice(list(menu)) if randomize else next(iter(menu))

        if kind in ("treasure", "other_reward", "card_pick"):
            # Take the first item or bundle. Prefer a Strike for deck picks.
            return first(STRIKE) or next(i for i in menu if i)

        cards = {i: scores.get(name, 0.0) for i, name in menu.items() if name.startswith("CARD.")}
        best = max(cards, key=cards.get, default=None)
        good = best if best and cards[best] > self.min_score else None
        if kind == "card_reward":
            return good or 0
        if kind == "rest":
            heal = first("heal")
            upgrade = next(iter(cards), None) if self.first_upgrade else best
            return heal if hp < self.heal_below and heal else upgrade or heal or next(iter(menu))
        if kind == "shop":
            buy = best if self.buy_any else good
            return first("remove_strike") or (not bought_card and buy) or first("relic") or 0
        raise ValueError(f"Unexpected choice {kind}")


# Selected on tune-0 through tune-299. Rules() is the reference for each trial.
CHOSEN = Rules(heal_below=.60, min_score=0.0, random_events=True, random_neow=True, buy_any=True)
