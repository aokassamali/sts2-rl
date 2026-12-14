"""Export the game's card catalog and encode one opening Ironclad hand."""
import argparse
import json
import os
from pathlib import Path

import torch

from sts2rl.client import open_engine
from sts2rl.encoding.cards import CardEncoder, encode_hands
from sts2rl.encoding.vocab import build_card_vocabs


def select_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            f"CUDA requested but unavailable (PyTorch {torch.__version__}, "
            f"CUDA build {torch.version.cuda}). Check nvidia-smi in WSL. "
            "Use STS2_DEVICE=cpu to run on CPU."
        )
    if requested not in ("cpu", "cuda"):
        raise SystemExit("STS2_DEVICE must be auto, cuda or cpu")
    return torch.device(requested)


def read_example(seed):
    with open_engine() as send:
        send({"cmd": "start_run", "character": "Ironclad",
              "ascension": 0, "lang": "en", "seed": seed})
        catalog = send({"cmd": "card_catalog"})
        state = send({"cmd": "enter_room", "type": "combat"})
        if state.get("decision") != "combat_play":
            raise RuntimeError(f"Expected an opening hand, got {state.get('decision')}")
        return catalog, state["hand"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default="FIRSTTURN")
    args = parser.parse_args()
    device = select_device(os.environ.get("STS2_DEVICE", "auto"))
    catalog, hand = read_example(args.seed)
    vocab = build_card_vocabs(catalog["cards"])

    # One hand is a batch of size one. The engine and PyTorch have separate seeds.
    batch = encode_hands([hand], vocab)
    torch.manual_seed(7)
    encoder = CardEncoder(vocab).to(device)
    # Pack once on CPU, then move the whole batch to the same device as the weights.
    inputs = [tensor.to(device) for tensor in batch]
    with torch.no_grad():
        vectors, present = encoder(*inputs)

    # Keep the catalog and its exact ID assignments together, outside Git.
    folder = Path(__file__).resolve().parent / "results" / "cards"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{catalog['game_build']}.json"
    data = json.dumps({**catalog, "vocab": vocab}, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text() != data:
        raise RuntimeError(f"Catalog changed for the same build. Check {path} before replacing it.")
    if not path.exists():
        path.write_text(data)

    hardware = torch.cuda.get_device_name(vectors.device) if vectors.is_cuda else "CPU"
    print(f"PyTorch {torch.__version__} | {vectors.device} | {hardware}")
    print(f"Projection: {encoder.project.weight.numel()} weights + {encoder.project.bias.numel()} biases")
    print(f"{len(vocab['card']) - 2} card IDs plus PAD and UNK | Ironclad A0 | {args.seed}")
    print("Slot  Vocab  Cost  Playable  Card and current stats")
    for card, token in zip(hand, batch[0][0].tolist()):
        stats = " ".join(f"{k}={v}" for k, v in (card.get("stats") or {}).items())
        print(f"{card['index']:>4}  {token:>5}  {card['cost']:>4}  "
              f"{str(card['can_play']):>8}  {card['id']}{'+' if card['upgraded'] else ''}  {stats}")
    print(f"Untrained vectors {tuple(vectors.shape)} | {present.sum().item()} real cards")
    print(f"Saved catalog and vocabulary in {path}")


if __name__ == "__main__":
    main()
