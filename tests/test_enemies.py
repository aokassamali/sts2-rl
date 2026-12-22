"""Synthetic battles for the encoder. No game installation is needed."""
import unittest

import torch

from sts2rl.encoding.enemies import EnemyEncoder, build_enemy_vocabs, encode_enemies


def slime(hp=12, intents=None, powers=None):
    return dict(id="MONSTER.SLIME", hp=hp, max_hp=15, block=0,
                intents=intents, powers=powers)


DEBUFF = {"type": "Debuff"}
MULTI = {"type": "Attack", "damage": 5, "hits": 3, "total_damage": 15}
STRENGTH = {"id": "POWER.STRENGTH", "amount": 4}


class EnemyTests(unittest.TestCase):
    def setUp(self):
        # Keep the same lookup tables for every input to this model.
        example = slime(intents=[MULTI, DEBUFF], powers=[STRENGTH])
        self.vocab = build_enemy_vocabs([[example]])
        self.encoder = EnemyEncoder(self.vocab)

    def test_one_non_damaging_intent(self):
        batch = encode_enemies([[slime(intents=[DEBUFF])]], self.vocab)
        self.assertEqual(batch["intent_ids"].shape, (1, 1, 1))
        self.assertEqual(batch["intent_ids"].item(), self.vocab["intent"]["Debuff"])
        self.assertNotEqual(batch["intent_ids"].item(), 0)
        self.assertEqual(batch["intent_damage"].item(), 0)
        self.assertEqual(batch["intent_hits"].item(), 0)

    def test_omitted_hits_means_one_even_at_zero_damage(self):
        for damage in (8, 0):
            with self.subTest(damage=damage):
                attack = {"type": "Attack", "damage": damage}
                batch = encode_enemies([[slime(intents=[attack])]], self.vocab)
                self.assertEqual(batch["intent_damage"].item(), damage)
                self.assertEqual(batch["intent_hits"].item(), 1)

    def test_two_intents_keep_damage_per_hit(self):
        batch = encode_enemies([[slime(intents=[MULTI, DEBUFF])]], self.vocab)
        self.assertEqual(batch["intent_damage"].tolist(), [[[5, 0]]])
        self.assertEqual(batch["intent_hits"].tolist(), [[[3, 0]]])

    def test_two_slimes_share_an_id_but_keep_separate_stats(self):
        first = dict(slime(hp=3), index=0)
        second = dict(slime(hp=12, powers=[STRENGTH]), index=1, block=2)
        batch = encode_enemies([[first, second]], self.vocab)
        token = self.vocab["enemy"]["MONSTER.SLIME"]
        self.assertEqual(batch["enemy_ids"].tolist(), [[token, token]])
        self.assertEqual(batch["enemy_stats"].tolist(), [[[3, 15, 0], [12, 15, 2]]])
        self.assertEqual(batch["power_ids"][0, 1, 0], self.vocab["power"][STRENGTH["id"]])
        self.assertEqual(batch["power_amounts"].tolist(), [[[0], [4]]])
        _, present = self.encoder(**batch)
        self.assertEqual(present.tolist(), [[True, True]])

    def test_no_intents_or_powers_is_still_a_real_enemy(self):
        missing_fields = dict(id="MONSTER.SLIME", hp=12, max_hp=15, block=0)
        for enemy in (slime(), slime(intents=[], powers=[]), missing_fields):
            batch = encode_enemies([[enemy]], self.vocab)
            vectors, present = self.encoder(**batch)
            self.assertEqual(vectors.shape, (1, 1, 64))
            self.assertTrue(present.item())
            self.assertTrue(torch.isfinite(vectors).all())

    def test_reordering_intents_and_powers_preserves_the_vector(self):
        plating = {"id": "POWER.PLATING", "amount": 2}
        original = slime(intents=[MULTI, DEBUFF], powers=[STRENGTH, plating])
        reversed_order = slime(intents=[DEBUFF, MULTI], powers=[plating, STRENGTH])
        battles = [[original, reversed_order]]
        vocab = build_enemy_vocabs(battles)
        batch = encode_enemies(battles, vocab)
        self.assertEqual(batch["power_amounts"].tolist(), [[[4, 2], [2, 4]]])
        vectors, _ = EnemyEncoder(vocab)(**batch)
        torch.testing.assert_close(vectors[0, 0], vectors[0, 1])

    def test_batch_padding_cannot_change_an_enemy(self):
        # Give every padded slot a nonzero bias so a missing mask is easy to catch.
        with torch.no_grad():
            self.encoder.intent_mlp[-1].bias.fill_(1)
            self.encoder.power_encoder.power_mlp[-1].bias.fill_(1)
            self.encoder.project.bias.fill_(1)
        little = [slime()]
        large = [slime(intents=[MULTI, DEBUFF], powers=[STRENGTH]), slime()]
        alone, _ = self.encoder(**encode_enemies([little], self.vocab))
        together, mask = self.encoder(**encode_enemies([little, large, []], self.vocab))
        self.assertEqual(together.shape, (3, 2, 64))
        self.assertEqual(mask.tolist(), [[True, False], [True, True], [False, False]])
        torch.testing.assert_close(alone[0, 0], together[0, 0])
        self.assertEqual(together[~mask].count_nonzero().item(), 0)

    def test_empty_encounter(self):
        vectors, mask = self.encoder(**encode_enemies([[]], self.vocab))
        self.assertEqual(vectors.shape, (1, 0, 64))
        self.assertEqual(mask.shape, (1, 0))

    def test_missing_cli_id_reports_the_problem(self):
        with self.assertRaisesRegex(ValueError, "sts2-cli-enemies.patch"):
            encode_enemies([[dict(slime(), id=None)]], self.vocab)

    def test_unseen_id_cannot_silently_change_the_vocab(self):
        with self.assertRaisesRegex(KeyError, "MONSTER.OTHER"):
            encode_enemies([[dict(slime(), id="MONSTER.OTHER")]], self.vocab)

    def test_gradients_reach_embeddings_and_skip_padding(self):
        enemies = [slime(), slime(intents=[MULTI], powers=[STRENGTH])]
        vectors, _ = self.encoder(**encode_enemies([enemies, []], self.vocab))
        vectors.square().mean().backward()
        for table in (self.encoder.enemy, self.encoder.intent,
                      self.encoder.power_encoder.power):
            grad = table.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad[2:].abs().sum().item(), 0)
            self.assertEqual(grad[0].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
