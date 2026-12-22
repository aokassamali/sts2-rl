"""Train the fight network: play a batch, learn from it, repeat.

    .venv-sts2/bin/python train_combat.py results/training/first --hours 6

Ctrl+C saves and stops. The same command picks up where it left off. Open progress.html in
that folder to see how it's going.
"""
import argparse
from collections import Counter
import csv
from dataclasses import fields
from itertools import count
import json
import math
from pathlib import Path
import signal
import time

import torch

from sts2rl.decks import practice_cards, random_deck
from sts2rl.loss import entropy, value_loss
from sts2rl.model import CombatNet
from sts2rl.progress import write_page
from sts2rl.reward import fight_reward
from sts2rl.sim import FightSim, Observation
from sts2rl.train import train_step


SLOTS = 256            # fights played at once
STEPS = 64             # moves per slot before learning
PASSES = 4             # times to learn from each batch
MINIBATCH = 2048
EVAL_FIGHTS = 50       # per enemy group
MAX_CARDS = 32         # hand plus cards offered by a choice, with random decks
WON, LOST = 1, 2


def tree(f, first, *rest):
    """Apply f to every tensor inside one or more observations."""
    if isinstance(first, torch.Tensor):
        return f(first, *rest)
    if isinstance(first, dict):
        return {k: tree(f, first[k], *(r[k] for r in rest)) for k in first}
    if isinstance(first, tuple):
        return tuple(tree(f, *xs) for xs in zip(first, *rest))
    return Observation(*(tree(f, *(getattr(o, x.name) for o in (first, *rest)))
                         for x in fields(Observation)))


def all_groups():
    with FightSim(["SHRINKER_BEETLE_WEAK"], slots=1) as sim:
        return sim.encounters


def deck_choices():
    with FightSim(["SHRINKER_BEETLE_WEAK"], slots=1) as sim:
        return practice_cards(sim.ironclad)


def training_fights(groups, cards, first):
    """Cycle through the enemy groups with a new seed each time, and a new deck if cards is given."""
    for k in count():
        fight = groups[k % len(groups)], str(first + k), 80
        yield (*fight, random_deck(first + k, cards)) if cards else fight


@torch.no_grad()
def play_batch(network, sim, obs, device):
    """Play STEPS moves in every slot. Return the moves, the ended fights and the next state."""
    moves, ended = [], []
    for _ in range(STEPS):
        obs = obs.to(device)
        scores, guesses = network(obs)
        chances = torch.softmax(scores, dim=1)
        picked = torch.multinomial(chances, 1).squeeze(1)
        chance = chances.gather(1, picked.unsqueeze(1)).squeeze(1)
        next_obs, results = sim.step(picked)
        fight = torch.tensor([r.number for r in results], device=device)
        moves.append((obs, picked, chance, guesses, fight))
        ended += [r for r in results if r.ended]
        obs = next_obs
    return tree(lambda *x: torch.cat(x), *moves), ended, obs


def split_finished(moves, ended, device):
    """Moves can only be learned from once their fight's reward is known."""
    fight = moves[4]
    low = int(fight.min())
    # Index by fight number: 0 still running, 1 finished, 2 cut off or crashed.
    status = torch.zeros(int(fight.max()) - low + 1, dtype=torch.long)
    reward = torch.zeros(len(status))
    for r in ended:
        status[r.number - low] = 1 if r.outcome in (WON, LOST) else 2
        if r.outcome in (WON, LOST):
            reward[r.number - low] = fight_reward(r.outcome == WON, r.hp, r.max_hp)
    status, reward = status.to(device)[fight - low], reward.to(device)[fight - low]
    finished, running = status == 1, status == 0
    return tree(lambda x: x[finished], moves), reward[finished], tree(lambda x: x[running], moves)


def learn(network, optimizer, moves, rewards):
    obs, picked, old_chances, guesses, _ = moves
    residuals = rewards - guesses
    for _ in range(PASSES):
        for i in torch.randperm(len(picked), device=picked.device).chunk(
                max(1, len(picked) // MINIBATCH)):
            loss = train_step(network, optimizer, tree(lambda x: x[i], obs), picked[i],
                              old_chances[i], residuals[i], rewards[i])
            if not math.isfinite(loss):
                raise RuntimeError(f"Loss became {loss}. The last checkpoint is still good.")

    with torch.no_grad():   # Measure on up to one minibatch.
        i = torch.randperm(len(picked), device=picked.device)[:MINIBATCH]
        scores, now = network(tree(lambda x: x[i], obs))
        chances = torch.softmax(scores, dim=1)
        ratio = chances.gather(1, picked[i].unsqueeze(1)).squeeze(1) / old_chances[i]
        return dict(value_loss=value_loss(now, rewards[i]).item(),
                    reward_spread=rewards.var().item(), entropy=entropy(chances).item(),
                    changed_over_20=((ratio - 1).abs() > 0.2).float().mean().item())


@torch.no_grad()
def evaluate(network, groups, device, cards=None, per_group=EVAL_FIGHTS, seeds="test"):
    """Play fixed held-out fights with the network's favorite move, or a random baseline."""
    fights = [(g, f"{seeds}-{k}", 80) for k in range(per_group) for g in groups]
    if cards:
        fights = [(*f, random_deck(" ".join(f[:2]), cards)) for f in fights]
    results = []
    generator = torch.Generator().manual_seed(0)
    with FightSim(groups, slots=SLOTS, fights=iter(fights),
                  max_cards=MAX_CARDS if cards else 10) as sim:
        obs = sim.reset()
        while len(results) < len(fights):
            if isinstance(network, str):
                odds = obs.moves[2].float()
                if network == "random cards":   # End the turn only when nothing is playable.
                    odds[:, 0] = 1e-9
                moves = torch.multinomial(odds, 1, generator=generator).squeeze(1)
            else:
                moves = network(obs.to(device))[0].argmax(dim=1)
            obs, step = sim.step(moves)
            results += [r for r in step if r and r.ended]
    return results


def summary(results):
    good = [r for r in results if r.outcome in (WON, LOST)]
    wins = [r for r in good if r.outcome == WON]
    return dict(fights=len(good), win_rate=len(wins) / len(good),
                reward=sum(fight_reward(r.outcome == WON, r.hp, r.max_hp) for r in good) / len(good),
                hp_when_won=sum(r.hp for r in wins) / max(1, len(wins)),
                bad=len(results) - len(good))


def by_group(results):
    fights, wins = Counter(), Counter()
    for r in results:
        if r.outcome in (WON, LOST):
            fights[r.encounter] += 1
            wins[r.encounter] += r.outcome == WON
    return {g: wins[g] / fights[g] for g in sorted(fights)}


def append(path, row):
    new = not path.exists()
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, row)
        if new:
            writer.writeheader()
        writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--eval-minutes", type=float, default=15)
    parser.add_argument("--random-decks", action="store_true",
                        help="add 0 to 15 random Ironclad cards to each fight's deck")
    parser.add_argument("--learning-rate", type=float, default=3e-4,
                        help="falls to 0 by the end of the run")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for the simulator")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    checkpoint = args.folder / "checkpoint.pt"
    device = "cuda"
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    # Windows moves data into slow system memory when the graphics card is full. PyTorch keeps
    # memory it no longer needs, so make it reuse that first.
    torch.cuda.set_per_process_memory_fraction(0.4)

    stopping = []
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stopping.append(True))

    groups = all_groups()
    cards = deck_choices() if args.random_decks else None
    saved = torch.load(checkpoint, map_location=device, weights_only=True) if checkpoint.exists() else None
    done = saved["done"] if saved else dict(seconds=0.0, moves=0, fights=0, batches=0, seed=0)
    limit = args.hours * 3600
    started = time.perf_counter() - done["seconds"]
    first_seed, first_fight = done["seed"], done["fights"]

    def show(state):
        done["seconds"] = time.perf_counter() - started
        try:
            write_page(args.folder, state, done["seconds"], limit)
        except Exception as error:   # A broken page must not stop the training.
            print("progress page:", error, flush=True)

    def test(player, name):
        show("testing")
        results = evaluate(player, groups, device, cards)
        row = dict(player=name, minutes=done["seconds"] / 60, moves=done["moves"], **summary(results))
        print("test", json.dumps(row), flush=True)
        with (args.folder / "tests.jsonl").open("a") as file:
            file.write(json.dumps(row | dict(groups=by_group(results))) + "\n")
        show("training")

    state = "crashed"
    try:
        with FightSim(groups, slots=SLOTS, threads=args.threads,
                      fights=training_fights(groups, cards, first_seed),
                      max_cards=MAX_CARDS if cards else 10) as sim:
            vocabs = dict(cards=sim.card_vocab, enemies=sim.enemy_vocab)
            network = CombatNet(sim.card_vocab, sim.enemy_vocab).to(device)
            optimizer = torch.optim.Adam(network.parameters(), lr=args.learning_rate)
            if saved:
                if saved["vocabs"] != vocabs:
                    raise RuntimeError("The simulator's lists of cards, enemies or powers changed")
                network.load_state_dict(saved["network"])
                optimizer.load_state_dict(saved["optimizer"])
            else:
                test("random", "random")
                test("random cards", "random cards")
                test(network, "untrained")

            def save():
                torch.save(dict(network=network.state_dict(), optimizer=optimizer.state_dict(),
                                vocabs=vocabs, done=done), checkpoint.with_suffix(".tmp"))
                checkpoint.with_suffix(".tmp").replace(checkpoint)

            next_test = done["seconds"] + args.eval_minutes * 60
            next_save = done["seconds"] + 60
            obs, waiting = sim.reset(), None
            while done["seconds"] < limit and not stopping:
                start = time.perf_counter()
                for group in optimizer.param_groups:
                    group["lr"] = args.learning_rate * (1 - done["seconds"] / limit)
                moves, ended, obs = play_batch(network, sim, obs, device)
                played = time.perf_counter() - start
                if waiting is not None:
                    moves = tree(lambda *x: torch.cat(x), waiting, moves)
                moves, rewards, waiting = split_finished(moves, ended, device)
                stats = learn(network, optimizer, moves, rewards)
                for r in ended:
                    if r.error:
                        print("simulator error:", r.error, flush=True)

                seconds = time.perf_counter() - start
                done["seconds"] = time.perf_counter() - started
                done["moves"] += SLOTS * STEPS
                done["fights"] += len(ended)
                done["batches"] += 1
                # Up to two fights per slot are playing or reserved. A restart skips past them.
                done["seed"] = first_seed + done["fights"] - first_fight + 2 * SLOTS
                outcomes = Counter(r.outcome for r in ended)
                row = dict(minutes=done["seconds"] / 60, moves=done["moves"], fights=done["fights"],
                           **{k: v for k, v in summary(ended).items() if k != "fights"}, **stats,
                           waiting=len(waiting[1]), moves_per_second=SLOTS * STEPS / seconds,
                           play_share=played / seconds, cut_off=outcomes[3], errors=outcomes[4])
                append(args.folder / "log.csv", row)
                if done["seconds"] >= next_save:
                    print(json.dumps({k: round(v, 3) for k, v in row.items()}), flush=True)
                    save()
                    show("training")
                    next_save = done["seconds"] + 60
                if done["seconds"] >= next_test:
                    test(network, "network")
                    next_test = done["seconds"] + args.eval_minutes * 60
            save()
            test(network, "network")
        state = "stopped" if stopping else "finished"
    finally:
        show(state)
        print(state, flush=True)


if __name__ == "__main__":
    main()
