"""Use a single-fight checkpoint on combat prompts from either simulator."""
from dataclasses import replace
from pathlib import Path

import torch

from sts2rl.model import CombatNet
from train_combat import tree


CHECKPOINT = Path(__file__).resolve().parents[2] / "results/training/piles/show-6/checkpoint.pt"


def load_fighter(sim, path=CHECKPOINT):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["vocabs"] != dict(cards=sim.card_vocab, enemies=sim.enemy_vocab):
        raise RuntimeError("Checkpoint and simulator card or enemy vocabularies differ")
    net = CombatNet(sim.card_vocab, sim.enemy_vocab)
    net.load_state_dict(saved["network"])
    return net.eval()


@torch.inference_mode()
def best_moves(net, obs, rows):
    """Return move indices in the original mask, including mandatory card picks."""
    fight = tree(lambda t: t.index_select(0, rows), replace(obs, run={}))
    pos, target, mask = fight.moves
    mask = mask & (pos <= fight.cards[0].shape[1])
    if not mask.any(1).all():
        raise ValueError("No legal fight move")
    # MoveScorer gathers positions before masking. A potion would index past
    # the end of CombatNet's sequence. Also skip scoring trailing padding.
    width = int(mask.any(0).nonzero()[-1]) + 1
    legal = mask[:, :width]
    moves = (pos[:, :width].masked_fill(~legal, 0), target[:, :width].masked_fill(~legal, 0), legal)
    return net(replace(fight, moves=moves))[0].argmax(1)
