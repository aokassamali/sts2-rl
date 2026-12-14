"""Small synthetic examples. No installed game or GPU needed."""
import unittest
from unittest.mock import patch

import torch

from inspect_hand import select_device
from sts2rl.encoding.cards import CardEncoder, encode_hands
from sts2rl.encoding.vocab import build_card_vocabs, build_vocab, encode_cards


ATTACK = dict(id="A", type="Attack", target_type="AnyEnemy", cost=1,
              upgraded=False, can_play=True, stats={"damage": 6})
COMBO = dict(ATTACK, id="B", cost=2, can_play=False, stats={"damage": 8, "debuff": 2})
CATALOG = [dict(card, effects=list(card["stats"])) for card in (ATTACK, COMBO)]


class CardTests(unittest.TestCase):
    def setUp(self):
        self.vocab = build_card_vocabs(CATALOG)
        self.encoder = CardEncoder(self.vocab)

    def test_device_selection(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(select_device("auto").type, "cpu")
            with self.assertRaisesRegex(SystemExit, "CUDA requested"):
                select_device("cuda")
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(select_device("auto").type, "cuda")
            self.assertEqual(select_device("cpu").type, "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "No CUDA device")
    def test_cuda_matches_cpu(self):
        batch = encode_hands([[ATTACK, COMBO], [ATTACK]], self.vocab)
        expected, mask = self.encoder(*batch)
        actual, gpu_mask = self.encoder.to("cuda")(*(x.to("cuda") for x in batch))
        self.assertTrue(actual.is_cuda)
        torch.testing.assert_close(actual.cpu(), expected)
        torch.testing.assert_close(gpu_mask.cpu(), mask)

    def test_vocab_and_lookup(self):
        ids = build_vocab(["B", "A", "A"])
        self.assertEqual(ids, build_vocab(["A", "B"]))
        self.assertEqual(encode_cards(["B", "A", "B", "X"], ids), [3, 2, 3, 1])
        with self.assertRaisesRegex(KeyError, "X"):
            encode_hands([[dict(ATTACK, id="X")]], self.vocab)

    def test_repeated_cards_and_padding(self):
        batch = encode_hands([[ATTACK, COMBO, ATTACK], [COMBO], []], self.vocab)
        vectors, present = self.encoder(*batch)
        self.assertEqual(vectors.shape, (3, 3, 64))
        self.assertEqual(present.tolist(), [[True, True, True], [True, False, False],
                                           [False, False, False]])
        self.assertEqual(vectors[~present].count_nonzero().item(), 0)
        torch.testing.assert_close(vectors[0, 0], vectors[0, 2])
        torch.testing.assert_close(vectors[0, 1], vectors[1, 0])

    def test_dynamic_values_and_effect_order(self):
        reordered = dict(COMBO, stats={"debuff": 2, "damage": 8})
        changed = dict(COMBO, stats={"damage": 9, "debuff": 2})
        hand = [COMBO, reordered, changed, dict(COMBO, cost=0), dict(COMBO, upgraded=True)]
        vectors, _ = self.encoder(*encode_hands([hand], self.vocab))
        torch.testing.assert_close(vectors[0, 0], vectors[0, 1])
        for other in vectors[0, 2:]:
            self.assertFalse(torch.allclose(vectors[0, 0], other))

    def test_empty_stats_and_empty_hands(self):
        for hand in ([], [dict(ATTACK, stats=None)]):
            vectors, _ = self.encoder(*encode_hands([hand], self.vocab))
            self.assertEqual(vectors.shape, (1, len(hand), 64))

    def test_gradients_reach_real_rows_only(self):
        batch = encode_hands([[ATTACK, COMBO], [ATTACK]], self.vocab)
        vectors, _ = self.encoder(*batch)
        vectors.square().mean().backward()
        for table in (self.encoder.card, self.encoder.effect):
            grad = table.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad[2:].abs().sum().item(), 0)
            self.assertEqual(grad[0].count_nonzero().item(), 0)
