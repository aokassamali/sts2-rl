using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Hooks;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.MonsterMoves.Intents;
using Sts2Sim.Core.Runs;
using Sts2Sim.Core.ValueProps;

sealed class CardPick(CardSelectionRequest request)
{
    public readonly CardSelectionRequest Request = request;
    public readonly List<CardModel> Picks = new();
    public readonly TaskCompletionSource<IReadOnlyList<CardModel>> Answer = new();
    public bool CanFinish => Picks.Count >= Request.MinCount || (Request.Cancelable && Picks.Count == 0);

    public bool Select(CardModel? card)
    {
        if (card != null) Picks.Add(card);
        return card == null || Picks.Count == Request.MaxCount;
    }

    public void Write(Frame frame, int row)
    {
        frame.Choosing[row] = true;
        frame.Picks[row, 0] = Request.MinCount;
        frame.Picks[row, 1] = Request.MaxCount;
        if (Request.Source is CardModel source) frame.Source[row] = Catalog.Card[source.Id];
    }
}

sealed class CombatView
{
    public static Player PreparePlayer(RunState run, int hp)
    {
        var player = Player.CreateForNewRun(ModelDb.Character<Ironclad>(), run);
        run.AddPlayer(player);
        player.Creature.SetMaxHpInternal(hp);
        player.Creature.SetCurrentHpInternal(hp);
        // Enemy RNG includes the floor and map position, even in injected rooms.
        run.AddVisitedMapCoord(run.Map.StartingMapPoint.coord);
        return player;
    }

    public static int Cost(CardModel card) => Math.Max(0, card.EnergyCost);

    public readonly record struct Intent(string Type, int? Damage = null, int? Hits = null);

    public static IEnumerable<Creature> LivingEnemies(CombatState state) =>
        state.Enemies.Where(enemy => enemy.IsAlive);

    public static Intent DescribeIntent(AbstractIntent intent, Creature enemy, Creature player)
    {
        string type = intent.IntentType.ToString();
        if (intent is not AttackIntent attack) return new Intent(type);

        // GetSingleDamage only reads the base value. Use the same pre-block modifiers
        // as CreatureCmd.DamageSingle, then the game's integer damage per hit.
        decimal damage = Hook.ModifyDamage(enemy.CombatState!, player, enemy, attack.DamageCalc!(),
            ValueProp.Move, null, null, out _);
        int hits = attack.Repeats;
        return new Intent(type, hits == 0 ? 0 : (int)damage, hits);
    }

    public readonly List<(CardModel? Card, Creature? Target, PotionModel? Potion)> Moves = new();
    public readonly Catalog.Preview Preview = new();
    private readonly SortedDictionary<Catalog.Face, int[]> piles = new();

    public void WritePiles(Frame frame, int row, Player player, PlayerCombatState? combat)
    {
        Preview.Clear(combat == null ? null : player.Creature.CombatState);
        piles.Clear();
        if (combat == null) Count(player.Deck, 0);
        else
        {
            Count(combat.DrawPile, 0);
            Count(combat.DiscardPile, 1);
            Count(combat.ExhaustPile, 2);
        }
        int col = 0;
        foreach (var (card, counts) in piles) frame.PileCard(row, col++, card, counts);

        void Count(CardPile pile, int index)
        {
            foreach (var card in pile.Cards)
            {
                var face = Preview.Read(card);
                if (!piles.TryGetValue(face, out var counts)) piles[face] = counts = new int[3];
                counts[index]++;
            }
        }
    }

    private IEnumerable<CardModel> Offered(CardPick choice, IReadOnlyList<CardModel> hand, bool runs)
    {
        var candidates = choice.Request.Candidates.Where(c => !hand.Contains(c));
        if (!runs) return candidates.OrderBy(Preview.Read);

        // Enchantments can differ even when previews match (e.g. Spiral).
        // Keep the original order within a face, and the first unpicked copy.
        var copies = new SortedDictionary<Catalog.Face, List<CardModel>>();
        foreach (var card in candidates)
        {
            var face = Preview.Read(card);
            if (!copies.TryGetValue(face, out var group)) copies[face] = group = new();
            int enchant = Catalog.Runs.Enchant(card);
            int i = group.FindIndex(c => Catalog.Runs.Enchant(c) == enchant);
            if (i < 0) group.Add(card);
            else if (choice.Picks.Contains(group[i])) group[i] = card;
        }
        return copies.Values.SelectMany(group => group);
    }

    public void Observe(Frame frame, int row, Player player, RunState run, CombatState state,
        CardPick? choice, bool ended = false)
    {
        var combat = player.PlayerCombatState!;
        var hand = combat.Hand.Cards;
        WritePiles(frame, row, player, combat);
        frame.Player(row, player, run, state.RoundNumber);
        var enemies = CombatView.LivingEnemies(state).ToArray();
        for (int i = 0; i < enemies.Length; i++)
            frame.Enemy(row, i, enemies[i], player.Creature);

        Moves.Clear();
        Moves.Add(default);
        frame.MoveMask[row, 0] = choice?.CanFinish ?? true;
        IReadOnlyList<CardModel> cards = hand;
        if (choice != null)
        {
            choice.Write(frame, row);
            cards = hand.Concat(Offered(choice, hand, frame.Run != null)).ToArray();
        }

        IReadOnlyList<Creature>? hittable = null;
        for (int i = 0; i < cards.Count; i++)
        {
            var card = cards[i];
            bool playable = i < hand.Count && card.CanPlay(out _);
            bool picked = choice?.Picks.Contains(card) ?? false;
            var zone = i < hand.Count ? CardZone.Hand : CardZone.Offer;
            frame.Card(row, i, card, Preview, zone, playable, picked);
            if (choice != null)
            {
                if (!picked && choice.Request.Candidates.Contains(card)) Add(null);
            }
            // Opening effects can win before the first decision. Only 0 collects that result.
            else if (playable && !ended)
            {
                if (card.TargetType == TargetType.AnyEnemy)
                {
                    hittable ??= state.HittableEnemies;
                    for (int e = 0; e < enemies.Length; e++)
                        if (hittable.Contains(enemies[e])) Add(enemies[e], e);
                }
                else if (card.TargetType is TargetType.AnyPlayer or TargetType.AnyAlly)
                {
                    foreach (var target in CombatTargetCandidates.ForCard(state, player, card.TargetType))
                        Add(target);
                }
                else Add(null);
            }

            void Add(Creature? target, int enemy = -1)
            {
                frame.Move(row, Moves.Count, i + 1, enemy);
                Moves.Add((card, target, null));
            }
        }

        if (frame.Run == null || choice != null) return;
        for (int slot = 0; slot < player.PotionSlots.Count; slot++)
        {
            if (player.PotionSlots[slot] is not { } potion) continue;
            if (potion.TargetType == TargetType.AnyEnemy)
            {
                for (int e = 0; e < enemies.Length; e++) AddPotion(enemies[e], e);
            }
            else
            {
                var target = potion.TargetType is TargetType.Self or TargetType.AnyPlayer or TargetType.AnyAlly
                    ? player.Creature : null;
                AddPotion(target);
            }

            void AddPotion(Creature? target, int enemy = -1)
            {
                if (!PotionCmd.CanUseManually(state, player, potion, target)) return;
                frame.Move(row, Moves.Count, frame.Run.FirstPotion + slot, enemy);
                Moves.Add((null, target, potion));
            }
        }
    }
}
