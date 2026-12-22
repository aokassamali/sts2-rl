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

    public static void WriteEffects(CardModel card, int row, int col, long[,,] ids, float[,,] amounts)
    {
        int pos = 0;
        foreach (string key in CardEffects[card.Id])
        {
            decimal value = (decimal)CardFaceBaseValues.Get(card, key);
            // Match the CLI hand preview, before any enemy is targeted.
            if (card.CombatState is { } state)
            {
                if (key == "Damage" && card.Type == CardType.Attack)
                    value = Hook.ModifyDamage(state, null, card.Owner.Creature, value, ValueProp.Move, card, null, out _);
                if (key == "Block")
                    value = Hook.ModifyBlock(state, card.Owner.Creature, value, ValueProp.Move, card, null, out _);
            }
            ids[row, col, pos] = Effect[key];
            amounts[row, col, pos++] = (int)value;
        }
    }
}
