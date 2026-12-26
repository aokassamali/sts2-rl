"""Batched Ironclad fights and runs against the local Sts2Bench server."""
from dataclasses import dataclass, field
from itertools import count
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import NamedTuple

import numpy as np
import torch

from sts2rl.encoding.player import player_features
from sts2rl.encoding.vocab import build_card_vocabs, build_vocab
from sts2rl.practice import KINDS


BENCH = Path(__file__).resolve().parents[1] / "sim/Sts2Bench/bin/Release/net9.0/Sts2Bench.dll"
CARDS = ("card_ids", "types", "targets", "numbers", "effect_ids", "amounts")
PILES = tuple("pile_" + name for name in CARDS)
ENEMIES = ("enemy_ids", "enemy_stats", "intent_ids", "intent_damage", "intent_hits",
           "power_ids", "power_amounts")
MOVES = ("card_pos", "target_pos", "move_mask")
RUN = ("choice", "boss", "relic_ids", "relic_counters", "potion_ids", "potion_slots",
       "room_types", "room_ahead", "event", "option_kinds", "option_keys", "option_relics",
       "option_potions", "option_prices", "card_prices", "bundle", "asked_key", "asked_relic",
       "card_enchants", "option_gold", "option_hp", "option_max_hp")


@dataclass
class Observation:
    cards: tuple
    enemies: dict
    player: tuple
    moves: tuple
    choosing: torch.Tensor
    source: torch.Tensor
    zone: torch.Tensor
    picked: torch.Tensor
    picks: torch.Tensor
    piles: tuple
    copies: torch.Tensor
    run: dict = field(default_factory=dict)

    def to(self, device):
        def group(values):
            return tuple(x.to(device) for x in values)

        return Observation(group(self.cards), {k: v.to(device) for k, v in self.enemies.items()},
                           group(self.player), group(self.moves), self.choosing.to(device),
                           self.source.to(device), self.zone.to(device), self.picked.to(device),
                           self.picks.to(device), group(self.piles), self.copies.to(device),
                           {k: v.to(device) for k, v in self.run.items()})


def _observation(data):
    incoming = (data["intent_damage"] * data["intent_hits"]).sum(axis=(1, 2))
    stats = [player_features(*row, damage)
             for row, damage in zip(data["player"].tolist(), incoming.tolist())]

    def tensor(name):
        return torch.from_numpy(data[name])

    player = (torch.tensor(stats, dtype=torch.float32, device="cpu"), tensor("player_power_ids"),
              tensor("player_power_amounts"))
    run = {}
    if "choice" in data.dtype.names:
        run = {k: tensor(k) for k in RUN}
        run["act"] = tensor("act") if "act" in data.dtype.names else torch.ones_like(run["choice"])
        run["boss2"] = tensor("boss2")
    return Observation(tuple(map(tensor, CARDS)), {k: tensor(k) for k in ENEMIES}, player,
                       tuple(map(tensor, MOVES)), tensor("choosing"), tensor("source"),
                       tensor("zone"), tensor("picked"), tensor("picks"),
                       tuple(map(tensor, PILES)), tensor("copies"), run)


class Result(NamedTuple):
    """Outcome codes are 0 running, 1 won, 2 lost, 3 cut off and 4 error."""

    number: int
    encounter: str
    seed: str
    outcome: int
    hp: int
    max_hp: int
    turns: int
    decisions: int
    error: str | None

    @property
    def ended(self):
        return self.outcome != 0


class Position(NamedTuple):
    id: int
    kind: str
    slot: int
    number: int
    act: int
    floor: int
    bosses_beaten: int

    @property
    def boss_step(self):
        return 3 if self.kind == "final_boss_2" else self.bosses_beaten


class SaveAttempt(NamedTuple):
    number: int
    kind: str
    id: int       # Zero if the simulator refused the save.
    evicted: int  # Zero if nothing was evicted.


@dataclass(frozen=True)
class Restart:
    """Play a copy of a saved position with new luck, or the original luck for replay."""

    position: int | Position
    seed: int | str
    exact: bool = False


class RunResult(NamedTuple):
    """Floors count from 1 at Neow. bosses_beaten counts acts cleared.

    boss_step counts kills in reward order, skipping 3 for a lone final boss.
    boss_lost and boss_share apply only on a death in that boss fight.
    """

    number: int
    seed: str
    outcome: int
    hp: int
    max_hp: int
    floor: int
    decisions: int
    error: str | None
    act: int = 1
    bosses_beaten: int = 0
    start: int | None = None
    bosses_at_start: int = 0
    boss_step_at_start: int = 0
    boss_step: int = 0
    boss_lost: int = 0
    boss_share: float = 0.

    @property
    def ended(self):
        return self.outcome != 0


class _Sim:
    def __init__(self, items, slots, threads, max_cards, random_loadout=False, runs=False,
                 max_decisions=None, acts=1, coverage=None, ascension=0, saves=0, record=False):
        self.slots = slots
        self._rows = np.arange(slots)
        self._items = items if callable(items) else enumerate(items)
        self._numbers = count()
        self._runs = runs
        self._saves = saves
        self._record = record
        self._next = [None] * slots
        self._empty = list(range(slots))
        allowed = sorted(os.sched_getaffinity(0))
        if not 1 <= threads <= len(allowed):
            raise ValueError(f"threads must be between 1 and {len(allowed)}")
        dotnet = shutil.which("dotnet") or str(Path.home() / ".dotnet/dotnet")
        args = [dotnet, str(BENCH), "--serve", "--slots", str(slots), "--threads", str(threads)]
        if max_cards is not None:
            args.extend(["--max-cards", str(max_cards)])
        if runs:
            args.extend(["--runs", "--ascension", str(ascension)])
            if record:
                args.append("--record")
            if saves:
                args.extend(["--saves", str(saves)])
            if acts != 1:
                args.extend(["--acts", str(acts)])
            if coverage is not None:
                args.extend(["--coverage", str(coverage)])
        if max_decisions is not None:
            args.extend(["--max-decisions", str(max_decisions)])
        if random_loadout:
            args.append("--random-loadout")
        # Pin before exec so the runtime's own threads inherit the same CPU limit.
        self._stderr = tempfile.TemporaryFile()
        try:
            os.sched_setaffinity(0, allowed[:threads])
            self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self._stderr)
        finally:
            os.sched_setaffinity(0, allowed)
        try:
            line = self.process.stdout.readline()
            if not line:
                self._died()
            header = json.loads(line)
            self.encounters = header["encounters"]
            self._vocabs(header["catalog"])
            if runs:
                names = header["run"]
                self.run_vocab = {key: build_vocab(names[key + "s"])
                                  for key in ("relic", "potion", "event", "enchantment")}
                for key in ("choice", "room_type", "option_kind"):
                    self.run_vocab[key] = {"<PAD>": 0, **{s: i for i, s in enumerate(names[key + "s"], 1)}}
            rarity = {c["id"]: c["rarity"] for c in header["catalog"]["cards"]}
            self.ironclad = [(card, rarity[card]) for card in header["ironclad"]]
            self._frame = np.dtype([(a["name"], a["dtype"], tuple(a["shape"]))
                                    for a in header["arrays"]])
            fields = [("move", "<i4"), ("encounter", "<i4"), ("hp", "<i4"), ("length", "<i4"),
                      ("seed", f"S{header['seed_bytes']}"), ("deck_size", "<i4"),
                      ("deck", "<i4", header["max_deck"])]
            if saves:
                fields.append(("position", "<i8"))
            self._request = np.zeros(slots, dtype=fields)
        except BaseException:
            self.close()
            raise

    def _vocabs(self, catalog):
        self.card_vocab = build_card_vocabs(catalog["cards"])
        ids = dict(card=[c["id"] for c in catalog["cards"]], type=catalog["types"],
                   target=catalog["targets"], effect=catalog["effects"],
                   enemy=catalog["enemies"], intent=catalog["intents"], power=catalog["powers"])
        self.enemy_vocab = {key: build_vocab(ids[key]) for key in ("enemy", "intent", "power")}
        for key, vocab in (self.card_vocab | self.enemy_vocab).items():
            labels = ids[key]
            if len(labels) + 2 != len(vocab) or any(vocab.get(s) != i for i, s in enumerate(labels, 2)):
                raise ValueError(f"Server and Python disagree on {key} numbering")

    def _reserve(self, row):
        item = (next(self._numbers), self._items(row)) if callable(self._items) else next(self._items, None)
        if item is None:
            self._request["encounter"][row] = -1
            return None
        number, game = item
        start, bosses, step = None, 0, 0
        if self._runs and isinstance(game, Restart):
            start = game.position.id if isinstance(game.position, Position) else game.position
            if start not in self.positions:
                raise ValueError(f"Position {start} is no longer in this simulator's save pool")
            bosses = self.positions[start].bosses_beaten
            step = self.positions[start].boss_step
            seed, hp, index, deck = game.seed, 0, 2 if game.exact else 1, None
        elif self._runs:
            seed, hp = game if isinstance(game, tuple) else (game, 0)
            if hp < 0:
                raise ValueError("HP must be nonnegative")
            index, deck = 0, None
        else:
            encounter, seed, hp, deck = (*game, None) if len(game) == 3 else game
            index = self.encounters.index(encounter)
        seed = str(seed)
        raw = seed.encode()
        if len(raw) > self._request.dtype["seed"].itemsize:
            raise ValueError("Seed is too long for Sts2Bench")
        request = (0, index, hp, len(raw), raw, -1, 0)
        self._request[row] = (*request, start or 0) if self._saves else request
        if deck is not None:
            ids = self._request["deck"][row]
            if len(deck) > len(ids):
                raise ValueError(f"Deck exceeds {len(ids)} cards")
            self._request["deck_size"][row] = len(deck)
            for i, card in enumerate(deck):
                index = self.card_vocab["card"].get(card, 0)
                if index < 2:
                    raise ValueError(f"Unknown card {card}")
                ids[i] = index
        return (number, seed, start, bosses, step) if self._runs else (number, encounter, seed)

    def _exchange(self, moves=None):
        while self._empty:
            i = self._empty[0]
            self._next[i] = self._reserve(i)
            self._empty.pop(0)
        if moves is not None:
            self._request["move"] = moves
        buffer = bytearray(self._frame.itemsize)
        try:
            self.process.stdin.write(b"\0" if moves is None else b"\1")
            self.process.stdin.write(self._request)
            self.process.stdin.flush()
            if self.process.stdout.readinto(buffer) != len(buffer):
                self._died()
        except BrokenPipeError:
            self._died()
        data = np.frombuffer(buffer, self._frame)[0]
        if self._record:
            line = self.process.stdout.readline()
            if not line:
                self._died()
            self.details = json.loads(line)
            self.player_stats = data["player"]
        self._mask = data["move_mask"]
        if self._saves:
            self._request["position"].fill(0)
        return data

    def reset(self):
        data = self._exchange()
        self._current = self._next.copy()
        self._empty = list(range(self.slots))
        if self._saves:
            self._read_saves(data)
        return _observation(data)

    def step(self, moves):
        """Return the new observation and one result per slot, or None for an exhausted slot."""
        if isinstance(moves, torch.Tensor):
            moves = moves.cpu().numpy()
        moves = np.asarray(moves)
        if moves.shape != (self.slots,) or moves.dtype.kind not in "iu":
            raise ValueError(f"Expected {self.slots} integer moves")
        if ((moves < 0).any() or (moves >= self._mask.shape[1]).any()
                or not self._mask[self._rows, moves].all()):
            raise ValueError("Move forbidden by the current mask")
        data = self._exchange(moves)
        if self._runs:
            boss_results = data["boss_result"].tolist()
        results = []
        for i, values in enumerate(data["result"].tolist()):
            game = self._current[i]
            if game is None:
                results.append(None)
                continue
            error = None
            if values[0] == 4:
                message = data["error"][i].tobytes().rstrip(b"\0").decode(errors="replace")
                where = "" if self._runs else f" encounter={game[1]}"
                seed = game[1] if self._runs else game[2]
                error = f"slot={i}{where} seed={seed} {message}"
            if self._runs:
                act, bosses = values[5:] or (1, int(values[0] == 1))
                step, lost, removed, full = boss_results[i]
                result = RunResult(*game[:2], *values[:5], error, act, bosses, *game[2:],
                                   step, lost, removed / full if full else 0.)
            else:
                result = Result(*game, *values, error)
            results.append(result)
            if result.ended:
                self._current[i] = self._next[i]
                self._empty.append(i)
        if self._saves:
            self._read_saves(data)
        return _observation(data), results

    def _died(self):
        status = self.process.wait()
        self._stderr.seek(0)
        message = self._stderr.read().decode(errors="replace").strip()
        raise RuntimeError(f"Sts2Bench exited {status}: {message}")

    def close(self):
        if self._stderr.closed:
            return
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        self.process.stdout.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self._stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FightSim(_Sim):
    """Fights are (encounter, seed, hp) with an optional fourth item, a deck of card IDs.
    Each slot reserves one next fight. Move 0 collects a win or error during entry
    without adding a decision. Exhausted slots accept only 0 and return None.
    """

    def __init__(self, encounters, slots=64, threads=1, seed=0, hp=80, fights=None,
                 max_cards=10, random_loadout=False):
        if fights is None:
            fights = ((encounters[k % len(encounters)], str(seed + k), hp) for k in count())
        super().__init__(fights, slots, threads, max_cards, random_loadout)


class RunSim(_Sim):
    """Play seeds, (seed, HP) pairs or Restarts. Each slot reserves its next game one step in.

    seeds can be an iterable or a function of the slot returning its next game.
    saves keeps that many positions per kind. saved lists new positions for this frame,
    and attempts also reports refusals and evictions.
    record exposes raw player_stats and details per slot. view and buttons describe
    the current observation. fights and final belong to the preceding step.
    """

    def __init__(self, seeds, slots=64, threads=1, max_cards=None, max_decisions=None, acts=1,
                 coverage=None, ascension=0, saves=0, record=False):
        if acts not in (1, 2, 3):
            raise ValueError("acts must be 1, 2 or 3")
        if type(ascension) is not int or not 0 <= ascension <= 10:
            raise ValueError("ascension must be between 0 and 10")
        if type(saves) is not int or saves < 0:
            raise ValueError("saves must be a nonnegative integer")
        self.ascension = ascension
        self.saved = []
        self.attempts = []
        self.positions = {}
        self.save_skips = dict.fromkeys(KINDS, 0)
        super().__init__(seeds, slots, threads, max_cards, runs=True, max_decisions=max_decisions,
                         acts=acts, coverage=coverage, ascension=ascension, saves=saves, record=record)

    def _read_saves(self, data):
        self.saved = []
        self.attempts = []
        changes = data["saved"]
        for row in np.flatnonzero(changes[:, 0]):
            index, key, evicted, bosses = changes[row].tolist()
            kind = KINDS[index - 1]
            number = self._current[row][0]
            self.attempts.append(SaveAttempt(number, kind, key, evicted))
            if not key:
                self.save_skips[kind] += 1
                continue
            act, floor = data["player"][row, 8:10].tolist()
            position = Position(key, kind, int(row), number, act, floor, bosses)
            self.saved.append(position)
            self.positions[key] = position
            if evicted:
                del self.positions[evicted]

    @property
    def current_seeds(self):
        """Seeds of the current observation, including replacements after a step."""
        return [game[1] if game else None for game in self._current]
