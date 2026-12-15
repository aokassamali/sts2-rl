# Test the enemy encoder

From your existing sts2-rl checkout in WSL, use the Python environment that ran the hand demo. The first two commands leave the game files alone.

```bash
bash scripts/inspect_enemies.sh --test
bash scripts/inspect_enemies.sh --sample
```

The script uses the project's .venv-sts2 if present, then the active Python with PyTorch. If neither has PyTorch, the CPU fallback uses uv to fetch PyTorch and NumPy.

## Start with one test

Open tests/test_enemies.py and find `test_one_non_damaging_intent`. It gives one enemy a single Debuff, then checks its three fields. Each tensor contains exactly one number, so `.item()` reads that number. The intent ID must identify Debuff even though both damage and hits are zero.

In sts2rl/encoding/enemies.py, find the line that stores the intent ID. Moving it inside the damage check would erase the Debuff. That would give it the same ID as an empty slot.

The sample exercises three cases using the same species. All three should share a vocabulary ID and each should keep a separate vector. The output shape is (1, 3, 64).

| Input | Damage per hit | Hits |
|---|---:|---:|
| Debuff with no damage field | 0 | 0 |
| Attack with zero damage and no hits field | 0 | 1 |
| Attack with 5 damage and 3 hits | 5 | 3 |

## Try a live opening fight

This command applies patches/sts2-cli-enemies.patch to your local CLI if needed and builds it with .NET. It opens one Ironclad A0 combat, prints the enemy data, and exits without choosing an action.

```bash
bash scripts/inspect_enemies.sh --seed FIRSTTURN
```

By default the demo uses CUDA if PyTorch detects it. Set STS2_DEVICE=cuda to require CUDA or STS2_DEVICE=cpu to choose CPU. If the patch check fails, inspect the differences in the local CLI before proceeding.

## Follow the data

1. `build_enemy_vocabs` uses internal game IDs for enemies and powers, and intent types for intents. A target index of zero is valid. A vocabulary ID of zero means padding.
2. `encode_enemies` keeps the order supplied by the CLI, pads each list on the right and returns seven named tensors. A missing or null list counts as empty.
3. `encoder(**batch)` passes each tensor by name. Each small network processes its own list of features before the sum. The mask clears bias from padded entries.
4. The final projection combines 32 identity features, 16 intent features, 16 power features and 3 stats into a 64-number vector. The returned boolean mask tells later layers which enemies exist.

This is an inspection demo with untrained weights. Its vocabulary covers only the displayed encounter. Before training, build a fixed vocabulary across the intended content, save it with the weights and reuse it. The current strict lookups raise a KeyError for unseen IDs so you can see when coverage is incomplete.
