"""Play runs, finish pieces at the map and learn from them."""
from collections import defaultdict
from dataclasses import replace
from time import perf_counter
from typing import NamedTuple

import torch

from sts2rl.agents.baseline import menu_offsets
from sts2rl.credit import choice_credit, value_target
from sts2rl.loss import entropy, ppo_loss, total_loss, value_loss
from sts2rl.reward import run_reward
from sts2rl.sim import Observation
from train_combat import MINIBATCH, STEPS, tree


class Moves(NamedTuple):
    obs: Observation
    picked: torch.Tensor
    chance: torch.Tensor
    guess: torch.Tensor
    reward: torch.Tensor
    fight: torch.Tensor
    on_map: torch.Tensor
    number: torch.Tensor       # Run number, even after the slot has been reused.


class Batch(NamedTuple):
    obs: Observation
    picked: torch.Tensor
    chance: torch.Tensor
    fight: torch.Tensor
    piece: torch.Tensor
    credits: torch.Tensor
    targets: torch.Tensor


def decision_bytes(moves):
    sizes = []
    tree(lambda x: sizes.append(x.nbytes), moves)
    return sum(sizes) // len(moves.picked)


def combat_visible(obs):
    return (obs.player[0][:, 8] != 0) | obs.enemies["enemy_ids"].any(1)


def in_fight(obs, kinds):
    choice = obs.run["choice"]
    return (choice == kinds["fight"]) | ((choice == kinds["card_pick"]) & combat_visible(obs))


def width(ids):
    """Last occupied column across the batch, keeping holes and at least one column."""
    used = ids.reshape(-1, ids.shape[-1]).any(0).nonzero()
    return int(used[-1, 0]) + 1 if len(used) else 1


def crop(obs):
    """Trim CPU padding, keeping the transformer's positions in sync with the move scorer."""
    run = obs.run
    c, p = width(obs.cards[0]), width(obs.piles[0])
    e = width(obs.enemies["enemy_ids"])
    potions, rooms = width(run["potion_ids"]), width(run["room_types"])
    options, relics = width(run["option_kinds"]), width(run["relic_ids"])
    sizes = dict(potion_ids=potions, room_types=rooms, room_ahead=rooms,
                 relic_ids=relics, relic_counters=relics, bundle=c, card_prices=c, card_enchants=c)
    trimmed = {}
    for key, t in run.items():
        end = options if key.startswith("option_") else sizes.get(key)
        trimmed[key] = t if end is None else t[:, :end]

    enemies = {k: t[:, :e] for k, t in obs.enemies.items()}
    powers = width(enemies["power_ids"])
    for k in ("power_ids", "power_amounts"):
        enemies[k] = enemies[k][:, :, :powers]
    stats, ids, amounts = obs.player
    powers = width(ids)
    player = stats, ids[:, :, :powers], amounts[:, :, :powers]

    # Only potions, rooms and options follow the three piles in selectable positions.
    m = width(obs.moves[2])
    pos, target, mask = (t[:, :m] for t in obs.moves)
    cards = obs.cards[0].shape[1]
    foes = obs.enemies["enemy_ids"].shape[1]
    potion = 1 + cards + foes + 3
    room, option = menu_offsets(obs)
    new_pos = (pos - (pos >= potion) * (cards - c + foes - e)
               - (pos >= room) * (room - potion - potions)
               - (pos >= option) * (option - room - rooms))
    moves = new_pos, target - (target != 0) * (cards - c), mask
    return replace(obs, cards=tuple(t[:, :c] for t in obs.cards), zone=obs.zone[:, :c],
                   picked=obs.picked[:, :c], enemies=enemies, player=player, moves=moves,
                   piles=tuple(t[:, :p] for t in obs.piles), copies=obs.copies[:, :, :p], run=trimmed)


def _trim_packs(module, args):
    # RunNet computes 16 pack numbers even when fewer options reach OfferEncoder.
    *cards, options, packs = args
    return *cards, options, packs[:, :options.shape[1]]


def forward(network, obs, device):
    if not obs.cards:
        return network(obs.to(device))
    fight = combat_visible(obs)
    with network.offers.register_forward_pre_hook(_trim_packs):
        # The second forward paid off for learning, but cost more on rollout batches.
        if len(fight) <= 256 or fight.all() or not fight.any():
            return network(crop(obs).to(device))

        groups = fight.nonzero().flatten(), (~fight).nonzero().flatten()
        scores, guesses = [], []
        for rows in groups:
            part = tree(lambda t: t.index_select(0, rows), obs)
            s, g = network(crop(part).to(device))
            scores.append(s)
            guesses.append(g)

    moves = max(s.shape[1] for s in scores)
    scores = [torch.nn.functional.pad(s, (0, moves - s.shape[1]), value=-torch.inf) for s in scores]
    order = torch.cat(groups).argsort().to(device)
    return torch.cat(scores)[order], torch.cat(guesses)[order]


@torch.no_grad()
def play_batch(network, sim, obs, device, bosses, waiting=None, elites=None):
    """Keep observations on the CPU, including unfinished pieces from previous updates."""
    kinds = sim.run_vocab["choice"]
    steps = [waiting] if waiting is not None else []
    ended, seconds = [], 0.
    fight = in_fight(obs, kinds)
    if elites is not None:
        elites.observe(obs, sim.current_seeds, fight)
    for _ in range(STEPS):
        start = perf_counter()
        scores, guesses = forward(network, obs, device)
        chances = scores.softmax(1)
        picked = torch.multinomial(chances, 1)
        chance = chances.gather(1, picked).squeeze(1).cpu()
        picked, guesses = picked.squeeze(1).cpu(), guesses.cpu()
        seconds += perf_counter() - start

        following, results = sim.step(picked)
        floors = (obs.player[0][:, 11] * 50).round().long().tolist()
        # following may already show Neow for a different seed.
        rewards = []
        for i, (r, floor) in enumerate(zip(results, floors)):
            boss = r.bosses_beaten if r.bosses_beaten > bosses[i] else 0
            rewards.append(run_reward(r.floor - floor, boss))
            bosses[i] = 0 if r.ended else r.bosses_beaten
        next_fight = in_fight(following, kinds)
        if elites is not None:
            for i in elites.observe(following, sim.current_seeds, next_fight):
                if elites.bonus and not results[i].ended:
                    rewards[i] += elites.bonus
        steps.append(Moves(obs, picked, chance, guesses, torch.tensor(rewards), fight,
                           obs.run["choice"] == kinds["map"], torch.tensor([r.number for r in results])))
        ended.extend(r for r in results if r.ended)
        obs, fight = following, next_fight

    # A map reached on step 64 has no move (and hence no guess) in this batch yet.
    after = {}
    rows = (obs.run["choice"] == kinds["map"]).nonzero().flatten()
    if len(rows):
        start = perf_counter()
        _, guesses = forward(network, tree(lambda x: x[rows], obs), device)
        after = {results[i].number: v for i, v in zip(rows.tolist(), guesses.tolist()) if not results[i].ended}
        seconds += perf_counter() - start
    moves = Moves(*tree(lambda *xs: torch.cat(xs), *steps))
    return moves, ended, after, obs, seconds


def piece_credit(rewards, guesses, fight, on_map, floors, value_after):
    """One chain per fight, then one for all choices outside fights."""
    n = len(rewards)
    credit = [0.] * n
    i = 0
    while i < n:
        if not fight[i]:
            i += 1
            continue
        # A single route skips the map. Stop at the first screen on the new floor.
        j = i + 1
        while j < n and not on_map[j] and floors[j] == floors[i]:
            j += 1
        after = guesses[j] if j < n else value_after
        credit[i:j] = choice_credit(rewards[i:j], guesses[i:j], after)
        i = j

    # Reward screens passed credit back to the fight. Judge their own moves here.
    outside = [i for i in range(n) if not fight[i]]
    if outside:
        earned = [sum(rewards[i:j]) for i, j in zip(outside, outside[1:] + [n])]
        values = [guesses[i] for i in outside]
        for i, c in zip(outside, choice_credit(earned, values, value_after)):
            credit[i] = c
    return credit


def split_pieces(moves, ended, after):
    """Return the training batch and the moves still waiting for a boundary."""
    runs = defaultdict(list)
    for i, number in enumerate(moves.number.tolist()):
        runs[number].append(i)
    outcomes = {r.number: r.outcome for r in ended}
    guesses, on_map = moves.guess.tolist(), moves.on_map.tolist()
    columns = (moves.reward.tolist(), guesses, moves.fight.tolist(), on_map, moves.obs.player[0][:, 11].tolist())
    ready, credits, pieces, waiting = [], [], [], []

    def finish(rows, value_after):
        data = [[x[i] for i in rows] for x in columns]
        credits.extend(piece_credit(*data, value_after))
        pieces.extend([rows[0]] * len(rows))
        ready.extend(rows)

    for number, rows in runs.items():
        if outcomes.get(number) == 4:
            continue
        piece = []
        for i in rows:
            if on_map[i] and len(piece) >= STEPS:
                finish(piece, guesses[i])
                piece = []
            piece.append(i)
        if number in outcomes:
            finish(piece, 0.)
        elif number in after and len(piece) >= STEPS:
            finish(piece, after[number])
        else:
            waiting.extend(piece)

    rows = torch.tensor(ready, dtype=torch.long)
    credits = torch.tensor(credits)
    targets = value_target(credits, moves.guess[rows])
    keep = moves.obs.moves[2][rows].sum(1) > 1
    rows = rows[keep]
    batch = Batch(tree(lambda x: x[rows], moves.obs), moves.picked[rows], moves.chance[rows],
                  moves.fight[rows], torch.tensor(pieces, dtype=torch.long)[keep], credits[keep], targets[keep])
    pending = torch.tensor(waiting, dtype=torch.long)
    return batch, Moves(*tree(lambda x: x[pending], moves))


def standardize(credits, fight):
    result = torch.zeros_like(credits)
    for group in (fight, ~fight):
        values = credits[group]
        if len(values) > 1:
            result[group] = (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-8)
    return result


def learn(network, optimizer, batch, device, warmup):
    network.requires_grad_(not warmup)
    network.value.requires_grad_(True)
    advantages = standardize(batch.credits, batch.fight)
    stats = dict(value_loss=None, fight_entropy=None, outside_entropy=None, kl=0., steps=0, learned=0, pieces=0)
    if not len(batch.picked):
        return stats
    learned = set()
    for epoch in range(2):
        for rows in torch.randperm(len(batch.picked)).split(MINIBATCH):
            scores, guesses = forward(network, tree(lambda x: x[rows], batch.obs), device)
            chances = scores.softmax(1)
            new = chances.gather(1, batch.picked[rows, None].to(device)).squeeze(1)
            before = batch.chance[rows].to(device)
            ratio = new.detach() / before
            kl = (ratio - 1 - ratio.log()).mean().item()
            stats["kl"] = max(stats["kl"], kl)
            if kl > 0.045:
                return stats

            n = int(batch.fight[rows].sum())
            m = len(rows) - n
            mask = batch.fight[rows].to(device)
            inside = entropy(chances[mask]) if n else scores.new_zeros(())
            outside = entropy(chances[~mask]) if m else scores.new_zeros(())
            unsure = (n * inside + 5 * m * outside) / len(rows)
            value = value_loss(guesses, batch.targets[rows].to(device))
            policy = ppo_loss(new, before, advantages[rows].to(device))
            loss = total_loss(policy, value, unsure)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss. The last checkpoint is still good.")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 0.5)
            optimizer.step()
            if not stats["steps"]:  # Measure on the first random minibatch.
                stats.update(value_loss=value.item(), fight_entropy=inside.item() if n else None,
                             outside_entropy=outside.item() if m else None)
            stats["steps"] += 1
            if epoch == 0:
                learned.update(batch.piece[rows].tolist())
                stats["learned"] += len(rows)
                stats["pieces"] = len(learned)
    return stats
