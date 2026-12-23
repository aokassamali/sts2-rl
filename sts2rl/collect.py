"""Play 64 steps at a time and send finished pieces to the learner."""
from itertools import count
from multiprocessing import parent_process
from time import perf_counter
from typing import NamedTuple

import torch

from sts2rl.model import RunNet
from sts2rl.run_stats import EliteFights
from sts2rl.run_training import Batch, Groups, Moves, crop, play_batch, split_pieces
from sts2rl.sim import Observation, RunSim
from train_combat import WON


class State(NamedTuple):
    obs: Observation
    bosses: list
    elites: EliteFights
    waiting: Moves | None = None
    versions: torch.Tensor | None = None


class Finished(NamedTuple):
    batch: Batch
    versions: torch.Tensor  # One per eligible decision, including moves carried across rounds.


def training_seeds(counter):
    while True:
        with counter.get_lock():
            number = counter.value
            counter.value += 1
        yield f"train-{number}"


def rollout(network, sim, state, device, version, acts=1):
    """Keep the version of the policy that sampled each move through cuts and forced moves."""
    start = perf_counter()
    moves, ended, after, obs, seconds = play_batch(network, sim, state.obs, device, state.bosses,
                                                  state.waiting, state.elites)
    for r in ended:
        if r.error:
            print("simulator error:", r.error, flush=True)
    versions = torch.full((len(moves.picked),), version, dtype=torch.long)
    previous = 0 if state.versions is None else len(state.versions)
    if previous:
        versions[:previous] = state.versions
    batch, waiting, ready, pending = split_pieces(moves, ended, after, return_rows=True)
    state = State(obs, state.bosses, state.elites, waiting, versions[pending])
    errors = sum(r.outcome == 4 for r in ended)
    beaten = state.elites.finish(ended)
    counts = dict(moves=len(versions) - previous, ended=len(ended), wins=sum(r.outcome == WON for r in ended),
                  errors=errors, stalled=sum(r.outcome == 3 for r in ended), waiting=len(pending),
                  elites_beaten=round((beaten or 0) * (len(ended) - errors)),
                  play_seconds=perf_counter() - start - seconds, forward_seconds=seconds)
    if acts > 1:
        for act in range(1, acts + 1):
            counts[f"ended_act_{act}"] = sum(r.act == act for r in ended)
    return Finished(batch, versions[ready]), counts, state


def pack(finished, path):
    """Send two compact blocks in one file. The fight mask indexes both in decision order."""
    batch = finished.batch
    if batch.obs.cards:
        blocks = {}
        for kind, mask in ((True, batch.fight), (False, ~batch.fight)):
            rows = mask.nonzero().flatten()
            if len(rows):
                blocks[kind] = crop(batch.obs, rows)
        finished = Finished(batch._replace(obs=Groups.from_blocks(blocks, batch.fight)), finished.versions)
    torch.save(finished, path)


def unpack(path):
    with torch.serialization.safe_globals([Finished, Batch, Groups, Observation]):
        finished = torch.load(path, weights_only=True, mmap=True)
    path.unlink()
    return finished


def atomic_save(data, path):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def random_state(device):
    return dict(rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None)


def collect(args, folder, index, counter, published, queue):
    queue.cancel_join_thread()
    torch.manual_seed(args.seed + index)
    rng = folder / f"rng-{index}.pt"
    with RunSim(training_seeds(counter), slots=args.slots, threads=args.threads, max_decisions=3000,
                acts=args.acts, ascension=args.ascension) as sim:
        network = RunNet(sim.card_vocab, sim.enemy_vocab, sim.run_vocab, len(sim.encounters)).to(args.device)
        if rng.exists():
            saved = torch.load(rng, weights_only=True)
            torch.set_rng_state(saved["rng"])
            if args.device == "cuda" and saved["cuda_rng"] is not None:
                torch.cuda.set_rng_state(saved["cuda_rng"])
        state = State(sim.reset(), [0] * args.slots, EliteFights(sim, args.elite_bonus, args.acts))
        version = -1
        try:
            for number in count():
                if published.value != version:
                    version, weights = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
                    network.load_state_dict(weights)
                finished, counts, state = rollout(network, sim, state, args.device, version, args.acts)
                path = folder / f"batch-{index}-{number}.pt"
                pack(finished, path)
                del finished
                atomic_save(random_state(args.device), rng)
                queue.put((index, path, counts))
        finally:
            if parent_process().is_alive():
                atomic_save(random_state(args.device), rng)
