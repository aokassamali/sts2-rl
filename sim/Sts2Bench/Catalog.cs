using System.Collections.Concurrent;
using System.Text.Json;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Hooks;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Cards;
using Sts2Sim.Core.MonsterMoves.Intents;
using Sts2Sim.Core.ValueProps;

static class Catalog
{
    private static T[] Models<T>() where T : AbstractModel =>
        ModelDb.All<T>().OrderBy(m => m.Id.ToString(), StringComparer.Ordinal).ToArray();

    private static Dictionary<T, int> Index<T>(IEnumerable<T> values) where T : notnull =>
        values.Select((v, i) => (v, i)).ToDictionary(p => p.v, p => p.i + 2);

    private static readonly CardModel[] Cards = Models<CardModel>();
    private static readonly MonsterModel[] Enemies = Models<MonsterModel>();
    private static readonly PowerModel[] Powers = Models<PowerModel>();
    private static readonly string[] Intents = Enum.GetNames<IntentType>().Order(StringComparer.Ordinal).ToArray();
    private static readonly Dictionary<string, int> Effect = Index(CardFaceBaseValues.Keys.Order(StringComparer.Ordinal));
    private static readonly Dictionary<ModelId, string[]> CardEffects = Cards.ToDictionary(c => c.Id, EffectKeys);

    private static string[] EffectKeys(CardModel card) =>
        CardFaceBaseValues.Keys.Where(k => CardFaceBaseValues.Get(card, k) != 0).ToArray();

    public static readonly Dictionary<ModelId, int> Card = Index(Cards.Select(c => c.Id));
    public static readonly Dictionary<ModelId, int> Enemy = Index(Enemies.Select(e => e.Id));
    public static readonly Dictionary<ModelId, int> Power = Index(Powers.Select(p => p.Id));
    public static readonly Dictionary<string, int> Intent = Index(Intents);
    public static readonly Dictionary<CardType, int> Type =
        Index(Cards.Select(c => c.Type).Distinct().OrderBy(t => t.ToString(), StringComparer.Ordinal));
    public static readonly Dictionary<TargetType, int> Target =
        Index(Cards.Select(c => c.TargetType).Distinct().OrderBy(t => t.ToString(), StringComparer.Ordinal));

    public static CardModel NewCard(int id) => (CardModel)Cards[id - 2].MutableClone();

    public static object Describe() => new
    {
        cards = Cards.Select(c => new
        {
            id = c.Id.ToString(), rarity = c.Rarity.ToString(),
            type = c.Type.ToString(), target_type = c.TargetType.ToString(),
            effects = CardEffects[c.Id].Order(StringComparer.Ordinal).Select(k => k.ToLowerInvariant()),
        }),
        types = Type.Keys.Select(t => t.ToString()), targets = Target.Keys.Select(t => t.ToString()),
        effects = Effect.Keys.Select(k => k.ToLowerInvariant()),
        enemies = Enemies.Select(e => e.Id.ToString()), intents = Intents,
        powers = Powers.Select(p => p.Id.ToString()),
    };

    public static class Runs
    {
        public static readonly Dictionary<ModelId, int> Relic = Index(Models<RelicModel>().Select(r => r.Id));
        public static readonly Dictionary<ModelId, int> Potion = Index(Models<PotionModel>().Select(p => p.Id));
        public static readonly Dictionary<ModelId, int> Enchantment = Index(Models<EnchantmentModel>().Select(e => e.Id));
        public static readonly Dictionary<ModelId, int> Event = Index(Models<EventModel>().Select(e => e.Id));
        public static readonly string[] Rooms = Enum.GetValues<MapPointType>().Skip(1)
            .Select(t => t == MapPointType.Unknown ? "?" : Name(t.ToString())).ToArray();

        private static string Name(string name) => JsonNamingPolicy.SnakeCaseLower.ConvertName(name);

        public static object Describe() => new
        {
            choices = Enum.GetNames<ChoiceKind>().Select(Name), room_types = Rooms,
            relics = Relic.Keys.Select(r => r.ToString()), potions = Potion.Keys.Select(p => p.ToString()),
            enchantments = Enchantment.Keys.Select(e => e.ToString()),
            events = Event.Keys.Select(e => e.ToString()), option_kinds = Enum.GetNames<OptionKind>().Select(Name),
        };

        public static int Enchant(CardModel card) =>
            card.Enchantments.Count == 0 ? 0 : Enchantment[card.Enchantments[0].Id];

        private static readonly ConcurrentDictionary<(ModelId?, int), string> Keys = new();

        public static int OptionKey(ModelId? source, string key)
        {
            // FNV-1a is independent of the process salt used by string.GetHashCode().
            uint hash = 2166136261;
            foreach (char c in key) hash = unchecked((hash ^ c) * 16777619);
            int id = (int)(hash % 1023) + 1;
            string previous = Keys.GetOrAdd((source, id), key);
            if (previous != key)
                throw new InvalidOperationException($"Option key collision for {source}: {previous} and {key} ({id})");
            return id;
        }
    }

    public readonly record struct Face((int Id, int Type, int Target, int Cost, bool Upgraded) Card,
                                       (int Id, float Amount)[] Effects) : IComparable<Face>
    {
        public int CompareTo(Face other)
        {
            int order = Card.CompareTo(other.Card);
            return order != 0 ? order : Effects.AsSpan().SequenceCompareTo(other.Effects);
        }
    }

    // Share hooks across copies in one decision. Base values can change independently of upgrades.
    public sealed class Preview
    {
        private readonly Dictionary<(int Id, int Cost, bool Upgraded, string Key, decimal Base), int> cache = new();

        [Flags]
        private enum Modifier { Cost = 1, Damage = 2, Block = 4, All = Cost | Damage | Block }

        private static readonly Dictionary<Type, Modifier> Modifiers = ModelDb.All<AbstractModel>()
            .ToDictionary(m => m.GetType(), m => Overrides(m.GetType()));

        private static Modifier Overrides(Type type)
        {
            bool Has(string name) => type.GetMethod(name)?.DeclaringType != typeof(AbstractModel);
            Modifier result = 0;
            if (Has(nameof(AbstractModel.TryModifyEnergyCostInCombat)) ||
                Has(nameof(AbstractModel.TryModifyEnergyCostInCombatLate))) result |= Modifier.Cost;
            if (Has(nameof(AbstractModel.ModifyDamageAdditive)) || Has(nameof(AbstractModel.ModifyDamageMultiplicative)) ||
                Has(nameof(AbstractModel.ModifyDamageCap))) result |= Modifier.Damage;
            if (Has(nameof(AbstractModel.ModifyBlockAdditive)) || Has(nameof(AbstractModel.ModifyBlockMultiplicative)))
                result |= Modifier.Block;
            return result;
        }

        private ICombatState? live;
        private Modifier modifiers;

        public void Clear(ICombatState? state)
        {
            cache.Clear();
            // CombatState stays attached through the reward screen. Deck and
            // reward cards should show base values there (e.g. Strike Dummy).
            live = state;
            modifiers = 0;
            // The board is read-only while writing a frame. Test once for hooks
            // that would otherwise scan all the same listeners for every card.
            if (state != null)
                foreach (var model in state.RunState.IterateHookListeners(state))
                    modifiers |= Modifiers.GetValueOrDefault(model.GetType(), Modifier.All);
        }

        // Their BlockVar describes power stacks, independent of card block modifiers.
        private static ValueProp BlockProps(CardModel card) =>
            card is PillarOfCreation or Shroud ? ValueProp.Unpowered : ValueProp.Move;

        public Face Read(CardModel card)
        {
            int id = Card[card.Id];
            bool local = live != null && card.CombatState == live && (modifiers & Modifier.Cost) == 0;
            int cost = local ? Math.Max(0, card.LocalEnergyCost) : CombatView.Cost(card);
            var keys = CardEffects[card.Id];
            var effects = new (int, float)[keys.Length];
            for (int i = 0; i < keys.Length; i++)
            {
                string key = keys[i];
                decimal value = (decimal)CardFaceBaseValues.Get(card, key);
                bool damage = key == "Damage" && (card.Type == CardType.Attack || card is MadScience);
                if (live != null && (damage || key == "Block") && card.CombatState is { } state)
                {
                    var input = (id, cost, card.IsUpgraded, key, value);
                    bool share = card.Enchantments.Count == 0;
                    if (share && state == live && (modifiers & (damage ? Modifier.Damage : Modifier.Block)) == 0)
                        value = Math.Max(0m, value);
                    else if (share && cache.TryGetValue(input, out int amount)) value = amount;
                    else
                    {
                        var hero = card.Owner.Creature;
                        value = damage
                            ? Hook.ModifyDamage(state, null, hero, value, ValueProp.Move, card, null, out _)
                            : Hook.ModifyBlock(state, hero, value, BlockProps(card), card, null, out _);
                        if (share) cache[input] = (int)value;
                    }
                }
                effects[i] = (Effect[key], (int)value);
            }
            return new Face((id, Type[card.Type], Target[card.TargetType], cost, card.IsUpgraded), effects);
        }
    }
}
