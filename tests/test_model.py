"""Transformer tests on made-up vectors. No game installation needed."""
import unittest

import torch

from sts2rl.model import CombatTransformer, MoveScorer, ValueHead


def real(batch, count):
    return torch.ones(batch, count, dtype=torch.bool)


def fight(model, player, *things):
    """Run the transformer without the four things only a full run has."""
    batch = player.shape[0]
    return model(player, *things, *(torch.zeros(batch, 0, 64), real(batch, 0)) * 4)


class CombatTransformerTests(unittest.TestCase):
    def setUp(self):
        self.model = CombatTransformer()
        self.player = torch.randn(1, 64)
        self.cards = torch.randn(1, 5, 64)
        self.enemies = torch.randn(1, 2, 64)
        self.piles = torch.randn(1, 3, 64)

    def test_player_five_cards_two_enemies_and_three_piles_give_eleven_vectors(self):
        out, mask = fight(self.model, self.player, self.cards, real(1, 5),
                          self.enemies, real(1, 2), self.piles)
        self.assertEqual(out.shape, (1, 11, 64))
        self.assertTrue(mask.all())

    def test_padding_cannot_change_a_fight(self):
        alone, _ = fight(self.model, self.player, self.cards[:, :3], real(1, 3),
                              self.enemies[:, :1], real(1, 1), self.piles)
        # Fill the padded slots with large values so a missing mask is easy to catch.
        cards, enemies = self.cards.repeat(2, 1, 1), self.enemies.repeat(2, 1, 1)
        cards[1, 3:], enemies[1, 1:] = 50, 50
        card_mask, enemy_mask = real(2, 5), real(2, 2)
        card_mask[1, 3:], enemy_mask[1, 1:] = False, False
        together, mask = fight(self.model, self.player.repeat(2, 1), cards, card_mask,
                               enemies, enemy_mask, self.piles.repeat(2, 1, 1))
        self.assertEqual(mask.sum(dim=1).tolist(), [11, 8])
        torch.testing.assert_close(alone[0], together[1][mask[1]],
                                   atol=1e-5, rtol=1e-4)
        self.assertEqual(together[~mask].count_nonzero().item(), 0)

    def test_changing_an_enemy_changes_how_a_card_is_read(self):
        inputs = (self.player, self.cards, real(1, 5))
        before, _ = fight(self.model, *inputs, self.enemies, real(1, 2), self.piles)
        after, _ = fight(self.model, *inputs, torch.randn(1, 2, 64), real(1, 2), self.piles)
        self.assertFalse(torch.allclose(before[0, 1], after[0, 1]))

    def test_changing_any_pile_changes_how_a_card_is_read(self):
        inputs = (self.player, self.cards, real(1, 5), self.enemies, real(1, 2))
        before, _ = fight(self.model, *inputs, self.piles)
        for pile in range(3):
            changed = self.piles.clone()
            changed[0, pile] = torch.randn(64)
            after, _ = fight(self.model, *inputs, changed)
            self.assertFalse(torch.allclose(before[0, 1], after[0, 1]))

    def test_full_run_order_matches_the_server(self):
        sizes = dict(cards=32, enemies=6, piles=3, potions=8, rooms=7, options=16, relics=24)
        starts = dict(cards=1, enemies=33, piles=39, potions=42, rooms=50, options=57, relics=73)
        things = {k: torch.randn(3, n, 64) for k, n in sizes.items()}
        masks = {k: torch.zeros(3, n, dtype=torch.bool) for k, n in sizes.items() if k != "piles"}
        player = torch.randn(3, 64)
        for only in masks:
            # The first run holds one thing, in the first slot of its kind.
            shown = {k: m.clone() for k, m in masks.items()}
            shown[only][0, 0] = True
            inputs = [x for k in things for x in ([things[k]] + ([shown[k]] if k in shown else []))]
            out, mask = self.model(player, *inputs)
            self.assertEqual(out.shape, (3, 97, 64))
            self.assertEqual(mask[0].nonzero().flatten().tolist(),
                             sorted([0, 39, 40, 41, starts[only]]))
            self.assertEqual(mask[1].nonzero().flatten().tolist(), [0, 39, 40, 41])

    def test_a_relic_changes_how_a_card_is_read(self):
        none = (torch.zeros(1, 0, 64), real(1, 0))
        inputs = (self.player, self.cards, real(1, 5), self.enemies, real(1, 2), self.piles)
        before, after = (self.model(*inputs, *none * 3, torch.randn(1, 1, 64), real(1, 1))[0]
                         for _ in range(2))
        self.assertFalse(torch.allclose(before[0, 1], after[0, 1]))

    def test_empty_hand(self):
        out, _ = fight(self.model, self.player, torch.zeros(1, 0, 64), real(1, 0),
                            self.enemies, real(1, 2), self.piles)
        self.assertEqual(out.shape, (1, 6, 64))
        self.assertTrue(torch.isfinite(out).all())


class MoveScorerTests(unittest.TestCase):
    def setUp(self):
        self.scorer = MoveScorer()
        self.out = torch.randn(2, 8, 64)
        # Fight 1: End turn, Strike enemy 1, Strike enemy 2, Defend.
        # Fight 2: End turn and Strike enemy 1, then two padded moves.
        self.card_pos = torch.tensor([[0, 1, 1, 2], [0, 3, 0, 0]])
        self.target_pos = torch.tensor([[0, 6, 7, 0], [0, 6, 0, 0]])
        self.move_mask = torch.tensor([[True] * 4, [True, True, False, False]])
        self.scores = self.scorer(self.out, self.card_pos, self.target_pos, self.move_mask)

    def test_each_move_is_scored_from_its_own_card_and_target(self):
        self.assertEqual(self.scores.shape, (2, 4))
        for fight, move in self.move_mask.nonzero().tolist():
            card = self.out[fight, self.card_pos[fight, move]]
            target = self.out[fight, self.target_pos[fight, move]]
            expected = self.scorer.score(torch.cat([card, target])).item()
            self.assertAlmostEqual(self.scores[fight, move].item(), expected, places=5)

    def test_fake_moves_have_no_chance_even_when_legal_scores_are_low(self):
        with torch.no_grad():
            self.scorer.score[-1].bias.fill_(-1000)
        scores = self.scorer(self.out, self.card_pos, self.target_pos, self.move_mask)
        chances = scores.softmax(dim=1)
        self.assertEqual(chances[~self.move_mask].tolist(), [0, 0])
        torch.testing.assert_close(chances.sum(dim=1), torch.ones(2))

    def test_learning_from_a_padded_fight_gives_finite_gradients(self):
        self.scores.log_softmax(dim=1)[:, 1].sum().backward()
        for weight in self.scorer.parameters():
            self.assertTrue(torch.isfinite(weight.grad).all())
        self.assertGreater(self.scorer.score[0].weight.grad.abs().sum().item(), 0)


class ValueHeadTests(unittest.TestCase):
    def test_one_guess_per_fight_for_any_number_of_fights(self):
        head = ValueHead()
        for fights in (1, 3, 256):
            self.assertEqual(head(torch.randn(fights, 8, 64)).shape, (fights,))

    def test_each_guess_reads_that_fights_player(self):
        head, out = ValueHead(), torch.randn(3, 8, 64)
        before = head(out)
        changed = out.clone()
        changed[1, 0] += 1      # Fight 2's player
        changed[2, 1:] += 1     # Everything except fight 3's player
        after = head(changed)
        self.assertEqual((before != after).tolist(), [False, True, False])

    def test_the_guess_depends_on_the_enemies_through_the_transformer(self):
        model, head = CombatTransformer(), ValueHead()
        player, cards = torch.randn(1, 64), torch.randn(1, 5, 64)
        guesses = []
        for _ in range(2):
            out, _ = fight(model, player, cards, real(1, 5), torch.randn(1, 2, 64), real(1, 2),
                           torch.zeros(1, 3, 64))
            guesses.append(head(out).item())
        self.assertNotEqual(*guesses)


class SizeTests(unittest.TestCase):
    def test_default_settings_are_two_layers_four_heads_and_twice_the_width_inside(self):
        layers = CombatTransformer().transformer.layers
        self.assertEqual(len(layers), 2)
        self.assertEqual(layers[0].self_attn.num_heads, 4)
        self.assertEqual(layers[0].linear1.out_features, 128)

    def test_each_setting_reaches_the_transformer(self):
        model = CombatTransformer(256, layers=6, heads=8)
        layers = model.transformer.layers
        self.assertEqual(len(layers), 6)
        self.assertEqual(layers[0].self_attn.num_heads, 8)
        self.assertEqual(layers[0].linear1.out_features, 512)
        weights = sum(p.numel() for p in model.parameters())
        self.assertEqual(weights, 3162624)

    def test_a_wider_transformer_scorer_and_value_head_fit_together(self):
        model, scorer, head = CombatTransformer(128, layers=4), MoveScorer(128), ValueHead(128)
        nothing = (torch.zeros(2, 0, 128), real(2, 0)) * 4
        out, mask = model(torch.randn(2, 128), torch.randn(2, 5, 128), real(2, 5),
                          torch.randn(2, 2, 128), real(2, 2), torch.randn(2, 3, 128), *nothing)
        self.assertEqual(out.shape, (2, 11, 128))
        positions = torch.zeros(2, 4, dtype=torch.long)
        self.assertEqual(scorer(out, positions, positions, real(2, 4)).shape, (2, 4))
        self.assertEqual(head(out).shape, (2,))


if __name__ == "__main__":
    unittest.main()
