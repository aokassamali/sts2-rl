"""Count observable Act 1 fights and decisions by seed."""
from collections import Counter

from sts2rl.agents.baseline import elite_ids, menu_offsets


class EliteFights:
    def __init__(self, sim, bonus=0.):
        self.ids = elite_ids(sim)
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


class EvaluationStats:
    def __init__(self, sim):
        self.elites = EliteFights(sim)
        self.kinds = sim.run_vocab["choice"]
        self.elite = sim.run_vocab["room_type"]["elite"]
        self.heal = sim.run_vocab["option_kind"]["heal"]
        self.maps, self.offers, self.taken = Counter(), Counter(), Counter()
        self.rests, self.heals = set(), set()

    def record(self, obs, seeds, moves, fighting):
        self.elites.observe(obs, seeds, fighting)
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

    def summary(self, runs):
        seeds = {r.seed for r in runs if not r.error}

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
