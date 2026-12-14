# Follow one Ironclad hand into PyTorch

From the repo root in WSL, with the same CLI setup used for the random agent, run

```bash
bash scripts/inspect_hand.sh
```

The script applies the catalog and potion shop patches to the local CLI and builds it. The demo reads the first hand of a direct A0 combat, prints it and exits without playing a card.

To verify your GPU in WSL, run

```bash
STS2_DEVICE=cuda bash scripts/inspect_hand.sh
```

This reuses an active CUDA build of PyTorch. Otherwise `uv` creates a local `.venv-sts2` and selects a PyTorch build using the detected driver. The first CUDA download can be several GB. The command stops if CUDA is unavailable. The first PyTorch output line reports the actual tensor device and GPU name.

The default mode prefers CUDA when visible to the selected PyTorch installation. It reuses `.venv-sts2` if present, then tries the active Python. With neither available it downloads a CPU build for the small demo. Use `STS2_DEVICE=cpu` to force CPU. The simulator and hand assembly run on CPU in every mode.

## Read the output

Find two copies of the same card. **Slot** tells the CLI which copy to play right now. **Vocab** tells the network which row to look up for that card identity. Copies share a vocabulary ID and can have different costs, upgrades and current stats. A plus sign marks an upgrade.

For a five-card hand, `(1, 5, 64)` means one hand, five cards and 64 numbers per card. The numbers start with random weights. The next step after encoding will be to use these vectors to score legal actions.

## Read the code

1. In `inspect_hand.py`, `read_example` asks the game for its catalog and one combat state. The catalog uses the same internal IDs as the hand. Local results go in `results/cards/<game-build>.json`. When training, save the exact vocabularies with the model so an update cannot silently move an embedding to another card.
2. In `sts2rl/encoding/vocab.py`, `build_card_vocabs` gives identities, types, targets and effect names their own number systems. `<PAD>` is zero. The hand encoder uses strict lookups so an unexpected ID is visible during development.
3. In `sts2rl/encoding/cards.py`, `encode_hands` preserves the order of each hand. It pads shorter hands with zeros to make a rectangular batch. The presence mask distinguishes a real, currently unplayable card from an empty slot.
4. In `CardEncoder.forward`, each effect amount multiplies its own eight-number embedding. `sum(dim=2)` combines effects within a card. `torch.cat` joins 32 identity features, 8 type features, 4 target features, 3 numbers (cost, upgraded, playable) and 8 effect features. A learned linear layer maps those 55 numbers to 64.

The demo uses current card stats. Per-enemy damage previews belong with the choice of target. They are outside this first card-only encoder.

## Test without the game

With PyTorch installed, run `python3 -m unittest discover -s tests -v`. The small synthetic hands check vocabulary stability, duplicate cards, missing stats, empty hands, padding and backpropagation.
