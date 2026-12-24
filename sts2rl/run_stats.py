"""Count observable fights and decisions by seed and act."""
from collections import Counter

from sts2rl.agents.baseline import elite_ids, menu_offsets


# HiveEncounters.BatchA and GloryEncounters.BatchA/B. The rules player stays Act 1 only.
LATER_ELITES = ("DECIMILLIPEDE_SEGMENT_FRONT", "DECIMILLIPEDE_SEGMENT_MIDDLE",
                "DECIMILLIPEDE_SEGMENT_BACK", "ENTOMANCER", "INFESTED_PRISM",
                "FLAIL_KNIGHT", "SPECTRAL_KNIGHT", "MAGI_KNIGHT", "MECHA_KNIGHT", "SOUL_NEXUS")


class EliteFights:
    def __init__(self, sim, bonus=0., acts=1):
        monsters = sim.enemy_vocab["enemy"]
        self.ids = elite_ids(sim) | {monsters["MONSTER." + e] for e in LATER_ELITES}
        if acts > 1:
            # Wrigglers also open Dense Vegetation. Phrog already keeps its helpers
            # in the active fight. Preserve the original Act 1 bonus on old runs.
            self.ids.remove(monsters["MONSTER.WRIGGLER"])
        self.bonus = bonus
        self.active = {}  # seed -> floor, even if only helpers are left
        self.fought = Counter()
        self.beaten = Counter()

    def observe(self, obs, seeds, fighting):
        """Return rows where this seed has just continued past an elite."""
        won = []
        floors = obs.player[0][:, 11].tolist()
        enemies = obs.enemies["enemy_ids"].tolist()
        for i, (seed, fight) in enumerate(zip(seeds, fighting.tolist())):
            if seed is None:
                continue
            if seed in self.active and (not fight or self.active[seed] != floors[i]):
                del self.active[seed]
                self.beaten[seed] += 1
                won.append(i)
            if fight and seed not in self.active and not self.ids.isdisjoint(enemies[i]):
                self.active[seed] = floors[i]
                self.fought[seed] += 1
        return won

    def finish(self, ended):
        """Mean for the runs completed during this update, excluding errors."""
        wins = []
        for r in ended:
            self.active.pop(r.seed, None)
            self.fought.pop(r.seed, None)
            beaten = self.beaten.pop(r.seed, 0)
            if not r.error:
                wins.append(beaten)
        return sum(wins) / len(wins) if wins else None


def boss_fights(run, fighting, boss=None):
    """A boss has no rooms ahead, except for the second final boss at A10."""
    at_boss = fighting & ~run["room_types"].any(1)
    if boss is not None:
        next_is_boss = run["room_types"][:, 0] == boss
        bosses_after = run["room_ahead"][:, 0, boss - 1, 1]
        at_boss |= fighting & (run["act"] == 3) & next_is_boss & (bosses_after == 0)
    return at_boss


class EvaluationStats:
    def __init__(self, sim, acts=1):
        self.elites = EliteFights(sim, acts=acts)
        self.kinds = sim.run_vocab["choice"]
        self.elite = sim.run_vocab["room_type"]["elite"]
        self.boss = sim.run_vocab["room_type"]["boss"] if acts == 3 and sim.ascension == 10 else None
        self.heal = sim.run_vocab["option_kind"]["heal"]
        self.at_boss = set()
        self.maps, self.offers, self.taken = Counter(), Counter(), Counter()
        self.rests, self.heals = set(), set()

    def record(self, obs, seeds, moves, fighting):
        seeds = [(s, a) if s is not None else None for s, a in zip(seeds, obs.run["act"].tolist())]
        self.elites.observe(obs, seeds, fighting)
        at_boss = boss_fights(obs.run, fighting, self.boss)
        self.at_boss.update(seeds[i] for i in at_boss.nonzero().flatten().tolist())
        room, option = menu_offsets(obs)
        for i, kind in enumerate(obs.run["choice"].tolist()):
            seed = seeds[i]
            if seed is None:
                continue
            if kind == self.kinds["map"]:
                self.maps[seed] += 1
                rooms = obs.run["room_types"][i]
                if self.elite in rooms:
                    self.offers[seed] += 1
                    pos = int(obs.moves[0][i, moves[i]])
                    if rooms[pos - room] == self.elite:
                        self.taken[seed] += 1
            elif kind == self.kinds["rest"]:
                # Miniature Tent can give several choices at the same rest site.
                site = (seed, float(obs.player[0][i, 11]))
                self.rests.add(site)
                pos = int(obs.moves[0][i, moves[i]])
                if pos >= option and int(obs.run["option_kinds"][i, pos - option]) == self.heal:
                    self.heals.add(site)

    def summary(self, runs, act=1):
        seeds = {(r.seed, act) for r in runs if not r.error and (act == 1 or r.act >= act)}

        def total(counts):
            return sum(counts[s] for s in seeds)

        n = len(seeds)
        maps, offers, taken = total(self.maps), total(self.offers), total(self.taken)
        rests = sum(s in seeds for s, _ in self.rests)
        heals = sum(s in seeds for s, _ in self.heals)
        return dict(elites_fought_per_run=total(self.elites.fought) / n if n else None,
                    elites_beaten_per_run=total(self.elites.beaten) / n if n else None,
                    map_choices=maps, elite_offers=offers, elites_taken=taken,
                    elite_offer_rate=offers / maps if maps else None,
                    elite_take_rate=taken / offers if offers else None,
                    rest_sites=rests, heals=heals, heal_rate=heals / rests if rests else None)
