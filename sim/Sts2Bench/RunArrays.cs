using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Relics;
using Sts2Sim.Core.Runs;

enum ChoiceKind { Fight = 1, CardPick, CardReward, Map, Rest, Shop, Event, Treasure, OtherReward }
enum OptionKind
{
    Heal = 1, Cook, Hatch, Dig, Lift, Kindle, Clone, Relic, Potion, EventOption,
    CardBundle, RewardAlternative, CardRemoval
}

readonly record struct EventAmounts(int Gold = 0, int Hp = 0, int MaxHp = 0);

sealed class RunArrays(Layout layout, int n, FrameSizes size)
{
    public const int Options = 16;
    private const int Rooms = 7;
    private static readonly int Types = Catalog.Runs.Rooms.Length;
    public int FirstPotion => 1 + size.Cards + size.Enemies + 3;
    public int FirstRoom => FirstPotion + size.Potions;
    public int FirstOption => FirstRoom + Rooms;

    private readonly long[] choice = layout.Add("choice", new long[n]);
    private readonly long[] boss = layout.Add("boss", new long[n]);
    private readonly long[,] relicIds = layout.Add("relic_ids", new long[n, size.Relics]);
    private readonly int[,] counters = layout.Add("relic_counters", new int[n, size.Relics]);
    private readonly long[,] potionIds = layout.Add("potion_ids", new long[n, size.Potions]);
    private readonly int[] slots = layout.Add("potion_slots", new int[n]);
    private readonly long[,] roomTypes = layout.Add("room_types", new long[n, Rooms]);
    private readonly int[,,,] ahead = layout.Add("room_ahead", new int[n, Rooms, Types, 2]);
    private readonly long[] events = layout.Add("event", new long[n]);
    private readonly long[,] kinds = layout.Add("option_kinds", new long[n, Options]);
    private readonly long[,] keys = layout.Add("option_keys", new long[n, Options]);
    private readonly long[,] relics = layout.Add("option_relics", new long[n, Options]);
    private readonly long[,] potions = layout.Add("option_potions", new long[n, Options]);
    private readonly int[,] prices = layout.Add("option_prices", new int[n, Options]);
    public readonly int[,] CardPrices = layout.Add("card_prices", new int[n, size.Cards]);
    public readonly long[,] Bundle = layout.Add("bundle", new long[n, size.Cards]);
    public readonly long[] AskedKey = layout.Add("asked_key", new long[n]);
    public readonly long[] AskedRelic = layout.Add("asked_relic", new long[n]);
    public readonly long[,] CardEnchants = layout.Add("card_enchants", new long[n, size.Cards]);
    private readonly int[,] gold = layout.Add("option_gold", new int[n, Options]);
    private readonly int[,] hp = layout.Add("option_hp", new int[n, Options]);
    private readonly int[,] maxHp = layout.Add("option_max_hp", new int[n, Options]);

    private readonly long[]? act = size.Full ? layout.Add("act", new long[n]) : null;

    public void Write(int row, ChoiceKind kind, Player player, int actNumber, int bossId, EventModel? current)
    {
        choice[row] = (long)kind;
        boss[row] = bossId;
        if (act != null) act[row] = actNumber;
        if (current != null) events[row] = Catalog.Runs.Event[current.Id];
        if (player.Relics.Count > size.Relics)
            throw new InvalidOperationException($"More than {size.Relics} relics");
        for (int i = 0; i < player.Relics.Count; i++)
        {
            var relic = player.Relics[i];
            relicIds[row, i] = Catalog.Runs.Relic[relic.Id];
            if (relic.IsUsedUp)
            {
                counters[row, i] = -1;
                continue;
            }
            // These combat badges aren't in VisibleContentProjection. Count
            // completed plays, not plays started (a selection may be pending).
            if (player.PlayerCombatState is { } combat && kind is ChoiceKind.Fight or ChoiceKind.CardPick)
            {
                switch (relic)
                {
                    case Kusarigama or Shuriken or OrnamentalFan or Kunai:
                        counters[row, i] = combat.AttackCardsPlayedThisTurn % 3;
                        continue;
                    case LetterOpener:
                        counters[row, i] = combat.SkillCardsPlayedThisTurn % 3;
                        continue;
                    case Pocketwatch watch:
                        counters[row, i] = watch.CardsPlayedThisTurnSnapshot;
                        continue;
                }
            }
            foreach (var value in VisibleContentProjection.ForRelic(relic).Values)
                if (value.Name == "DisplayAmount") counters[row, i] = int.Parse(value.Value);
        }
        if (player.PotionSlots.Count > size.Potions) throw new InvalidOperationException($"More than {size.Potions} potion slots");
        slots[row] = player.PotionSlots.Count;
        for (int i = 0; i < player.PotionSlots.Count; i++)
            if (player.PotionSlots[i] is { } potion) potionIds[row, i] = Catalog.Runs.Potion[potion.Id];
    }

    public void Room(int row, int col, MapPoint point, int[,] counts)
    {
        if (col >= Rooms) throw new InvalidOperationException($"More than {Rooms} rooms");
        roomTypes[row, col] = (long)point.PointType;
        for (int t = 0; t < Types; t++)
            for (int i = 0; i < 2; i++) ahead[row, col, t, i] = counts[t, i];
    }

    public void Option(int row, int col, OptionKind kind, int key, int relic, int potion, int price,
        EventAmounts amounts)
    {
        if (col >= Options) throw new InvalidOperationException($"More than {Options} options");
        kinds[row, col] = (long)kind;
        keys[row, col] = key;
        relics[row, col] = relic;
        potions[row, col] = potion;
        prices[row, col] = price;
        gold[row, col] = amounts.Gold;
        hp[row, col] = amounts.Hp;
        maxHp[row, col] = amounts.MaxHp;
    }
}

sealed class RoomCounts
{
    private readonly Dictionary<MapPoint, int[,]> cache = new();

    // Count descendants only, including the second boss behind the first at A10.
    public int[,] After(MapPoint point)
    {
        if (cache.TryGetValue(point, out var counts)) return counts;
        counts = new int[Catalog.Runs.Rooms.Length, 2];
        bool first = true;
        foreach (var child in point.Children)
        {
            var rest = After(child);
            for (int t = 0; t < counts.GetLength(0); t++)
            {
                int add = (int)child.PointType == t + 1 ? 1 : 0;
                int min = rest[t, 0] + add;
                if (first || min < counts[t, 0]) counts[t, 0] = min;
                counts[t, 1] = Math.Max(counts[t, 1], rest[t, 1] + add);
            }
            first = false;
        }
        return cache[point] = counts;
    }
}
