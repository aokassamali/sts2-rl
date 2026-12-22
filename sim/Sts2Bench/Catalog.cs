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

        public void Clear() => cache.Clear();

        public Face Read(CardModel card)
        {
            int id = Card[card.Id], cost = CombatView.Cost(card);
            var keys = CardEffects[card.Id];
            var effects = new (int, float)[keys.Length];
            for (int i = 0; i < keys.Length; i++)
            {
                string key = keys[i];
                decimal value = (decimal)CardFaceBaseValues.Get(card, key);
                bool damage = key == "Damage" && card.Type == CardType.Attack;
                if ((damage || key == "Block") && card.CombatState is { } state)
                {
                    var input = (id, cost, card.IsUpgraded, key, value);
                    bool share = card.Enchantments.Count == 0;
                    if (share && cache.TryGetValue(input, out int amount)) value = amount;
                    else
                    {
                        var hero = card.Owner.Creature;
                        value = damage
                            ? Hook.ModifyDamage(state, null, hero, value, ValueProp.Move, card, null, out _)
                            : Hook.ModifyBlock(state, hero, value, ValueProp.Move, card, null, out _);
                        if (share) cache[input] = (int)value;
                    }
                }
                effects[i] = (Effect[key], (int)value);
            }
            return new Face((id, Type[card.Type], Target[card.TargetType], cost, card.IsUpgraded), effects);
        }
    }
}
