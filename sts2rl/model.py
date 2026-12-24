"""The networks: one plays single fights, the other a whole act."""
import torch
from torch import nn

from sts2rl.encoding.cards import CardEncoder
from sts2rl.encoding.enemies import EnemyEncoder
from sts2rl.encoding.offers import OfferEncoder, option_packs
from sts2rl.encoding.options import OptionEncoder
from sts2rl.encoding.piles import PileEncoder
from sts2rl.encoding.player import PlayerEncoder
from sts2rl.encoding.potions import PotionEncoder
from sts2rl.encoding.relics import RelicEncoder
from sts2rl.encoding.rooms import RoomEncoder
from sts2rl.encoding.situation import SituationEncoder


class CombatTransformer(nn.Module):
    """Let everything the network can see look at everything else."""

    def __init__(self, width=64, layers=2, heads=4):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=2 * width, dropout=0.0, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=layers, enable_nested_tensor=False
        )

    def forward(self, player, cards, card_mask, enemies, enemy_mask, piles,
                potions, potion_mask, rooms, room_mask,
                options, option_mask, relics, relic_mask):
        """Return one vector per thing, [batch, things, width], and a mask of the real ones.

        Moves find things by position, so this order must match the server's. In a full
        run: player 0, cards 1, enemies 33, piles 39, potions 42, rooms 50, options 57,
        relics 73, and 97 things in total.
        """
        player = player.unsqueeze(1)                             # [batch, 1, width]
        everything = torch.cat([player, cards, enemies, piles,
                                potions, rooms, options, relics], dim=1)

        player_mask = torch.ones(player.shape[0], 1, dtype=torch.bool,
                                 device=player.device)
        # An empty pile is still real: it says a reshuffle is coming.
        pile_mask = torch.ones(piles.shape[0], 3, dtype=torch.bool, device=piles.device)
        mask = torch.cat([player_mask, card_mask, enemy_mask, pile_mask,
                          potion_mask, room_mask, option_mask, relic_mask], dim=1)

        # Our masks say True for real. PyTorch wants True for padding.
        out = self.transformer(everything, src_key_padding_mask=~mask)
        return out.masked_fill(~mask.unsqueeze(-1), 0), mask


class MoveScorer(nn.Module):
    """Give every legal move one score from its card and its target."""

    def __init__(self, width=64):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(width + width, width),
            nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, out, card_pos, target_pos, move_mask):
        """Return [batch, moves] scores. Positions index the transformer's vectors.

        Position 0 is the player. It stands in for a missing card or target, so
        End turn is (0, 0) and Defend is (its card, 0).
        """
        fights = torch.arange(out.shape[0], device=out.device).unsqueeze(1)
        cards = out[fights, card_pos]                    # [batch, moves, width]
        targets = out[fights, target_pos]                # [batch, moves, width]

        pair = torch.cat([cards, targets], dim=2)        # [batch, moves, 2 * width]
        scores = self.score(pair).squeeze(-1)            # [batch, moves]
        return scores.masked_fill(~move_mask, float("-inf"))


class ValueHead(nn.Module):
    """Guess how well each fight will go from here."""

    def __init__(self, width=64):
        super().__init__()
        self.value = nn.Sequential(
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, out):
        """Take the transformer's [batch, things, width] and return [batch] guesses."""
        player = out[:, 0]                       # [batch, width]
        return self.value(player).squeeze(-1)    # [batch]


class CombatNet(nn.Module):
    """The whole network: encoders, transformer, move scorer and value head."""

    def __init__(self, card_vocab, enemy_vocab, width=64, layers=2, heads=4):
        super().__init__()
        self.cards = CardEncoder(card_vocab, width)
        self.enemies = EnemyEncoder(enemy_vocab, width)
        self.player = PlayerEncoder(self.enemies.power_encoder, width)
        self.piles = PileEncoder(width)
        self.transformer = CombatTransformer(width, layers, heads)
        self.scorer = MoveScorer(width)
        self.value = ValueHead(width)
        # Some cards ask you to pick another card. These vectors tell the network that is
        # happening: which card asked, and which cards are offered or already picked.
        self.asked_by = nn.Embedding(len(card_vocab["card"]), width)
        self.zone = nn.Embedding(3, width, padding_idx=0)
        self.picked = nn.Parameter(torch.randn(width))

    def look(self, obs):
        """Encode everything a fight shows, before the transformer."""
        cards, card_mask = self.cards(*obs.cards)
        enemies, enemy_mask = self.enemies(**obs.enemies)
        player = self.player(*obs.player)
        player = player + obs.choosing.unsqueeze(1) * self.asked_by(obs.source)
        cards = cards + self.zone(obs.zone) + obs.picked.unsqueeze(2) * self.picked
        pile_cards, _ = self.cards(*obs.piles)
        piles = self.piles(pile_cards, obs.copies)
        return player, cards, card_mask, enemies, enemy_mask, piles

    def forward(self, obs):
        """Take an observation from FightSim. Return [batch, moves] scores and [batch] guesses."""
        player, cards, card_mask, enemies, enemy_mask, piles = self.look(obs)
        # A single fight has no potions, rooms, options or relics to show.
        nothing = (cards[:, :0], card_mask[:, :0]) * 4
        out, _ = self.transformer(player, cards, card_mask, enemies, enemy_mask, piles, *nothing)
        return self.scorer(out, *obs.moves), self.value(out)


class RunNet(CombatNet):
    """Play a whole act: everything CombatNet sees, plus what only a run has."""

    def __init__(self, card_vocab, enemy_vocab, run_vocab, encounter_count, width=64, layers=2, heads=4):
        super().__init__(card_vocab, enemy_vocab, width, layers, heads)
        self.relics = RelicEncoder(len(run_vocab["relic"]), width)
        self.potions = PotionEncoder(len(run_vocab["potion"]), width)
        self.rooms = RoomEncoder(len(run_vocab["room_type"]) - 1, width)    # it adds the empty row itself
        self.options = OptionEncoder(len(run_vocab["option_kind"]), self.relics, self.potions, width)
        self.situation = SituationEncoder(len(run_vocab["choice"]), len(run_vocab["event"]),
                                          encounter_count + 1, self.options, self.relics, width)
        self.offers = OfferEncoder(len(run_vocab["enchantment"]), width)
        # Shops add a third place for a card: in your deck, and you can pay to remove it.
        self.zone = nn.Embedding(4, width, padding_idx=0)
        # Choices outside fights get their own scorer and value head; fights keep the two above.
        self.outside_scorer = MoveScorer(width)
        self.outside_value = ValueHead(width)

    def load_state_dict(self, state, *args, **kwargs):
        """A network saved with one pair of heads uses that pair outside fights too."""
        state = dict(state)
        for old, new in (("scorer.", "outside_scorer."), ("value.", "outside_value.")):
            for name in [name for name in state if name.startswith(old)]:
                state.setdefault(new + name[len(old):], state[name])
        return super().load_state_dict(state, *args, **kwargs)

    def forward(self, obs):
        """Take an observation from RunSim. Return [batch, moves] scores and [batch] guesses."""
        run = obs.run
        player, cards, card_mask, enemies, enemy_mask, piles = self.look(obs)

        relics, relic_mask = self.relics(run["relic_ids"], run["relic_counters"])
        potions, potion_mask = self.potions(run["potion_ids"])
        rooms, room_mask = self.rooms(run["room_types"], run["room_ahead"])
        options, option_mask = self.options(
            run["option_kinds"], run["option_keys"], run["option_relics"],
            run["option_potions"], run["option_prices"], run["option_gold"],
            run["option_hp"], run["option_max_hp"])

        player = player + self.situation(run["choice"], run["event"], run["boss"],
                                         run["asked_key"], run["asked_relic"])
        packs = option_packs(run["bundle"])
        cards, options = self.offers(cards, run["card_prices"], run["bundle"],
                                     run["card_enchants"], options, packs)

        out, _ = self.transformer(player, cards, card_mask, enemies, enemy_mask, piles,
                                  potions, potion_mask, rooms, room_mask,
                                  options, option_mask, relics, relic_mask)
        # True for rows with a fight on screen: the round counter is running or an enemy is there.
        fight = (obs.player[0][:, 8] != 0) | enemy_mask.any(dim=1)    # [batch]
        scores = torch.where(fight.unsqueeze(1), self.scorer(out, *obs.moves),
                             self.outside_scorer(out, *obs.moves))    # [batch, moves]
        value = torch.where(fight, self.value(out), self.outside_value(out))    # [batch]
        return scores, value
