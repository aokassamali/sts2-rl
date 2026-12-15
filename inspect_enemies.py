"""Inspect one opening enemy lineup or a small synthetic encounter."""
import argparse
import os

import torch

from inspect_hand import select_device
from sts2rl.client import open_engine
from sts2rl.encoding.enemies import EnemyEncoder, build_enemy_vocabs, encode_enemies


def read_enemies(seed):
    with open_engine() as send:
        send({"cmd": "start_run", "character": "Ironclad", "ascension": 0,
              "seed": seed, "lang": "en"})
        state = send({"cmd": "enter_room", "type": "combat"})
        if state.get("decision") != "combat_play":
            raise RuntimeError(f"Expected combat, got {state.get('decision')}")
        return state["enemies"]


def sample_enemies():
    common = dict(id="MONSTER.EXAMPLE", max_hp=15, block=0, powers=None)
    return [
        dict(common, index=0, hp=12, intents=[{"type": "Debuff"}]),
        dict(common, index=1, hp=8, intents=[{"type": "Attack", "damage": 0}]),
        dict(common, index=2, hp=3, intents=[{"type": "Attack", "damage": 5, "hits": 3}]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Use three synthetic enemies")
    parser.add_argument("--seed", default="FIRSTTURN")
    args = parser.parse_args()
    device = select_device(os.environ.get("STS2_DEVICE", "auto"))
    enemies = sample_enemies() if args.sample else read_enemies(args.seed)

    # A one-off inspection can use a tiny vocabulary. A trained model needs a
    # fixed vocabulary across all battles, saved alongside its weights.
    battles = [enemies]
    vocab = build_enemy_vocabs(battles)
    batch = encode_enemies(battles, vocab)
    torch.manual_seed(7)
    encoder = EnemyEncoder(vocab).to(device).eval()
    inputs = {key: tensor.to(device) for key, tensor in batch.items()}
    with torch.no_grad():
        vectors, present = encoder(**inputs)

    print("Synthetic example" if args.sample else f"Ironclad A0 | {args.seed}")
    print("Slot  Vocab  HP    Block  Enemy and encoded intents (damage x hits)")
    for e, enemy in enumerate(enemies):
        descriptions = []
        for i, intent in enumerate(enemy.get("intents") or []):
            damage = batch["intent_damage"][0, e, i].item()
            hits = batch["intent_hits"][0, e, i].item()
            descriptions.append(f"{intent['type']} ({damage:g} x {hits:g})")
        token = batch["enemy_ids"][0, e].item()
        detail = ", ".join(descriptions) or "no intents"
        print(f"{enemy['index']:>4}  {token:>5}  {enemy['hp']:>2}  "
              f"{enemy['block']:>7}  {enemy['id']}  {detail}")
    print(f"Untrained vectors {tuple(vectors.shape)} | {present.sum().item()} enemies | {device}")
    print("Vocabulary IDs apply only to this inspection.")


if __name__ == "__main__":
    main()
