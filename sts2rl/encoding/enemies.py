"""Turn lists of CLI enemies into one 64-number vector per enemy."""
import torch
from torch import nn

from sts2rl.encoding.vocab import build_vocab


def _model_id(item):
    # The CLI's "index" is a target slot. Slot zero is a perfectly real enemy.
    if not item.get("id"):
        raise ValueError("Missing enemy or power ID. Apply sts2-cli-enemies.patch "
                         "and rebuild the CLI with bash scripts/inspect_enemies.sh")
    return item["id"]


def build_enemy_vocabs(battles):
    """Build once from reference battles. Keep the mappings with the model."""
    enemy_ids, intent_types, power_ids = [], [], []
    for battle in battles:
        for enemy in battle:
            enemy_ids.append(_model_id(enemy))
            for intent in enemy.get("intents") or []:
                intent_types.append(intent["type"])
            for power in enemy.get("powers") or []:
                power_ids.append(_model_id(power))

    return {
        "enemy": build_vocab(enemy_ids),
        "intent": build_vocab(intent_types),
        "power": build_vocab(power_ids),
    }


def encode_enemies(battles, vocab):
    """Each battle is state["enemies"]. Preserve target order and pad on the right."""
    batch_size = len(battles)
    max_enemies = max_intents = max_powers = 0
    for battle in battles:
        max_enemies = max(max_enemies, len(battle))
        for enemy in battle:
            intents = enemy.get("intents") or []
            powers = enemy.get("powers") or []
            max_intents = max(max_intents, len(intents))
            max_powers = max(max_powers, len(powers))

    enemy_shape = (batch_size, max_enemies)
    intent_shape = (batch_size, max_enemies, max_intents)
    power_shape = (batch_size, max_enemies, max_powers)

    enemy_ids = torch.zeros(enemy_shape, dtype=torch.long)
    enemy_stats = torch.zeros(*enemy_shape, 3)
    intent_ids = torch.zeros(intent_shape, dtype=torch.long)
    intent_damage = torch.zeros(intent_shape)
    intent_hits = torch.zeros(intent_shape)
    power_ids = torch.zeros(power_shape, dtype=torch.long)
    power_amounts = torch.zeros(power_shape)

    for b, battle in enumerate(battles):
        for e, enemy in enumerate(battle):
            enemy_ids[b, e] = vocab["enemy"][_model_id(enemy)]
            enemy_stats[b, e] = torch.tensor([
                enemy["hp"], enemy["max_hp"], enemy["block"]
            ])
            for i, intent in enumerate(enemy.get("intents") or []):
                # Debuffs have a real ID even when both numbers stay at zero.
                intent_ids[b, e, i] = vocab["intent"][intent["type"]]
                if "damage" in intent:
                    # The CLI reports per-hit damage. Older single hits omit "hits".
                    intent_damage[b, e, i] = intent["damage"]
                    intent_hits[b, e, i] = intent.get("hits", 1)
            for p, power in enumerate(enemy.get("powers") or []):
                power_ids[b, e, p] = vocab["power"][_model_id(power)]
                power_amounts[b, e, p] = power["amount"]

    return {
        "enemy_ids": enemy_ids,
        "enemy_stats": enemy_stats,
        "intent_ids": intent_ids,
        "intent_damage": intent_damage,
        "intent_hits": intent_hits,
        "power_ids": power_ids,
        "power_amounts": power_amounts,
    }


def scale_enemy_stats(stats):
    """HP and block / 100, like the player's. Waterfall Giant can show 999,999,999 HP."""
    return stats.clamp(max=1000) / 100


class PowerEncoder(nn.Module):
    """Turn each creature's powers into width // 4 numbers. The player can share it."""

    def __init__(self, vocab, width=64):
        super().__init__()
        half, quarter, eighth = width // 2, width // 4, width // 8
        self.power = nn.Embedding(len(vocab["power"]), eighth, padding_idx=0)
        self.power_mlp = nn.Sequential(
            nn.Linear(eighth + 1, half), nn.ReLU(), nn.Linear(half, quarter)
        )

    def forward(self, power_ids, power_amounts):
        # [batch, creatures, powers] in, [batch, creatures, width // 4] out.
        power_mask = power_ids != 0
        power_features = torch.cat([
            self.power(power_ids),
            power_amounts.unsqueeze(-1) / 10,
        ], dim=-1)
        power_vectors = self.power_mlp(power_features)
        power_vectors = power_vectors * power_mask.unsqueeze(-1)
        pooled_powers = power_vectors.sum(dim=2)
        return pooled_powers


class EnemyEncoder(nn.Module):
    """Share the same weights across all enemies, keeping their slots separate."""

    def __init__(self, vocab, width=64):
        super().__init__()
        half, quarter, eighth = width // 2, width // 4, width // 8
        self.enemy = nn.Embedding(len(vocab["enemy"]), half, padding_idx=0)
        self.intent = nn.Embedding(len(vocab["intent"]), eighth, padding_idx=0)
        self.intent_mlp = nn.Sequential(
            nn.Linear(eighth + 2, half), nn.ReLU(), nn.Linear(half, quarter)
        )
        self.power_encoder = PowerEncoder(vocab, width)
        self.project = nn.Linear(half + quarter + quarter + 3, width)

    def forward(self, *, enemy_ids, enemy_stats, intent_ids, intent_damage,
                intent_hits, power_ids, power_amounts):
        # Each intent has an identity, damage per hit and a hit count.
        intent_mask = intent_ids != 0
        intent_features = torch.cat([
            self.intent(intent_ids),
            intent_damage.unsqueeze(-1) / 10,
            intent_hits.unsqueeze(-1),
        ], dim=-1)
        intent_vectors = self.intent_mlp(intent_features)
        intent_vectors = intent_vectors * intent_mask.unsqueeze(-1)
        pooled_intents = intent_vectors.sum(dim=2)

        pooled_powers = self.power_encoder(power_ids, power_amounts)

        enemy_mask = enemy_ids != 0
        enemy_features = torch.cat([
            self.enemy(enemy_ids), pooled_intents, pooled_powers,
            scale_enemy_stats(enemy_stats),
        ], dim=-1)
        enemy_vectors = self.project(enemy_features)
        enemy_vectors = enemy_vectors * enemy_mask.unsqueeze(-1)
        return enemy_vectors, enemy_mask
