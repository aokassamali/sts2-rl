using System.Text;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Runs;

sealed class Layout
{
    private readonly List<(string Name, Array Data)> arrays = new();

    public T Add<T>(string name, T data) where T : class
    {
        arrays.Add((name, (Array)(object)data));
        return data;
    }

    public int Size => arrays.Sum(a => Buffer.ByteLength(a.Data));
    public object Describe() => arrays.Select(a => new
    {
        name = a.Name,
        dtype = a.Data.GetType().GetElementType()!.Name switch
        {
            "Int64" => "<i8", "Int32" => "<i4", "Single" => "<f4",
            "Boolean" => "?", "Byte" => "u1", _ => throw new NotSupportedException()
        },
        shape = Enumerable.Range(0, a.Data.Rank).Select(a.Data.GetLength),
    });

    public void ClearRow(int row)
    {
        foreach (var (_, data) in arrays)
        {
            int width = data.Length / data.GetLength(0);
            Array.Clear(data, row * width, width);
        }
    }

    public void Write(Stream output, byte[] buffer)
    {
        int offset = 0;
        foreach (var (_, data) in arrays)
        {
            int bytes = Buffer.ByteLength(data);
            Buffer.BlockCopy(data, 0, buffer, offset, bytes);
            offset += bytes;
            Array.Clear(data);
        }
        output.Write(buffer);
    }
}

sealed class CardArrays(Layout layout, int n, int cards, string prefix)
{
    private readonly long[,] cardIds = layout.Add(prefix + "card_ids", new long[n, cards]);
    private readonly long[,] types = layout.Add(prefix + "types", new long[n, cards]);
    private readonly long[,] targets = layout.Add(prefix + "targets", new long[n, cards]);
    private readonly float[,,] numbers = layout.Add(prefix + "numbers", new float[n, cards, 3]);
    private readonly long[,,] effectIds = layout.Add(prefix + "effect_ids", new long[n, cards, 5]);
    private readonly float[,,] amounts = layout.Add(prefix + "amounts", new float[n, cards, 5]);

    public void Write(int row, int col, Catalog.Face face, bool playable = false)
    {
        var card = face.Card;
        cardIds[row, col] = card.Id;
        types[row, col] = card.Type;
        targets[row, col] = card.Target;
        numbers[row, col, 0] = card.Cost;
        numbers[row, col, 1] = card.Upgraded ? 1 : 0;
        numbers[row, col, 2] = playable ? 1 : 0;
        for (int i = 0; i < face.Effects.Length; i++)
            (effectIds[row, col, i], amounts[row, col, i]) = face.Effects[i];
    }
}

enum CardZone { Hand = 1, Offer, ShopRemoval }

sealed class Frame(Layout layout, int n, int cards, bool runs = false)
{
    public const int Enemies = 6, Intents = 4, Powers = 12, PileCards = 40;

    private readonly CardArrays hand = new(layout, n, cards, "");
    private readonly CardArrays piles = new(layout, n, PileCards, "pile_");
    private readonly float[,,] copies = layout.Add("copies", new float[n, 3, PileCards]);
    private readonly long[,] enemyIds = layout.Add("enemy_ids", new long[n, Enemies]);
    private readonly float[,,] enemyStats = layout.Add("enemy_stats", new float[n, Enemies, 3]);
    private readonly long[,,] intentIds = layout.Add("intent_ids", new long[n, Enemies, Intents]);
    private readonly float[,,] damage = layout.Add("intent_damage", new float[n, Enemies, Intents]);
    private readonly float[,,] hits = layout.Add("intent_hits", new float[n, Enemies, Intents]);
    private readonly long[,,] powerIds = layout.Add("power_ids", new long[n, Enemies, Powers]);
    private readonly float[,,] powerAmounts = layout.Add("power_amounts", new float[n, Enemies, Powers]);
    private readonly int[,] playerStats = layout.Add("player", new int[n, 10]);
    private readonly long[,,] heroIds = layout.Add("player_power_ids", new long[n, 1, Powers]);
    private readonly float[,,] heroAmounts = layout.Add("player_power_amounts", new float[n, 1, Powers]);
    private readonly long[,] cardPos = layout.Add("card_pos", new long[n, 1 + cards * Enemies]);
    private readonly long[,] targetPos = layout.Add("target_pos", new long[n, 1 + cards * Enemies]);
    public readonly bool[,] MoveMask = layout.Add("move_mask", new bool[n, 1 + cards * Enemies]);
    public readonly bool[] Choosing = layout.Add("choosing", new bool[n]);
    public readonly int[,] Picks = layout.Add("picks", new int[n, 2]);
    public readonly long[] Source = layout.Add("source", new long[n]);
    private readonly long[,] zone = layout.Add("zone", new long[n, cards]);
    private readonly bool[,] picked = layout.Add("picked", new bool[n, cards]);
    private readonly int[,] result = layout.Add("result", new int[n, 5]);
    private readonly byte[,] error = layout.Add("error", new byte[n, 1024]);

    public readonly RunArrays? Run = runs ? new RunArrays(layout, n, cards) : null;

    public void Card(int row, int col, CardModel card, Catalog.Preview preview, CardZone location,
        bool playable, bool selected)
    {
        if (col >= cards) throw new InvalidOperationException($"More than {cards} cards");
        hand.Write(row, col, preview.Read(card), playable);
        if (Run != null) Run.CardEnchants[row, col] = Catalog.Runs.Enchant(card);
        zone[row, col] = (long)location;
        picked[row, col] = selected;
    }

    public void PileCard(int row, int col, Catalog.Face card, int[] counts)
    {
        if (col >= PileCards) throw new InvalidOperationException($"More than {PileCards} different pile cards");
        piles.Write(row, col, card);
        for (int i = 0; i < counts.Length; i++) copies[row, i, col] = counts[i];
    }

    public void Move(int row, int index, int position, int enemy = -1)
    {
        if (index >= MoveMask.GetLength(1)) throw new InvalidOperationException("Too many moves");
        cardPos[row, index] = position;
        targetPos[row, index] = enemy < 0 ? 0 : cards + 1 + enemy;
        MoveMask[row, index] = true;
    }

    public void Player(int row, Player player, RunState run, int round)
    {
        var hero = player.Creature;
        var combat = round == 0 && runs ? null : player.PlayerCombatState;
        playerStats[row, 0] = hero.CurrentHp;
        playerStats[row, 1] = hero.MaxHp;
        playerStats[row, 2] = hero.Block;
        playerStats[row, 3] = combat?.Energy ?? 0;
        playerStats[row, 4] = combat?.MaxEnergy ?? 0;
        playerStats[row, 5] = player.Gold;
        playerStats[row, 6] = round;
        playerStats[row, 7] = 0; // A0
        playerStats[row, 8] = run.CurrentActIndex + 1;
        playerStats[row, 9] = run.TotalFloor;
        WritePowers(row, 0, hero, heroIds, heroAmounts);
    }

    public void Enemy(int row, int col, Creature enemy, Creature hero)
    {
        if (col >= Enemies) throw new InvalidOperationException($"More than {Enemies} enemies");
        enemyIds[row, col] = Catalog.Enemy[enemy.Monster!.Id];
        enemyStats[row, col, 0] = enemy.CurrentHp;
        enemyStats[row, col, 1] = enemy.MaxHp;
        enemyStats[row, col, 2] = enemy.Block;
        WritePowers(row, col, enemy, powerIds, powerAmounts);
        int i = 0;
        foreach (var intent in enemy.Monster.NextMove?.Intents ?? [])
        {
            if (i >= Intents) throw new InvalidOperationException($"More than {Intents} intents");
            var info = CombatView.DescribeIntent(intent, enemy, hero);
            intentIds[row, col, i] = Catalog.Intent[info.Type];
            damage[row, col, i] = info.Damage ?? 0;
            hits[row, col, i++] = info.Hits ?? 0;
        }
    }

    private static void WritePowers(int row, int col, Creature creature, long[,,] ids, float[,,] amounts)
    {
        var powers = creature.Powers;
        if (powers.Count > Powers) throw new InvalidOperationException($"More than {Powers} powers");
        for (int i = 0; i < powers.Count; i++)
        {
            ids[row, col, i] = Catalog.Power[powers[i].Id];
            amounts[row, col, i] = powers[i].Amount;
        }
    }

    public void Result(int row, int outcome, Creature hero, int turns, int decisions)
    {
        result[row, 0] = outcome;
        result[row, 1] = hero.CurrentHp;
        result[row, 2] = hero.MaxHp;
        result[row, 3] = turns;
        result[row, 4] = decisions;
    }

    public void Error(int row, Exception ex)
    {
        result[row, 0] = 4;
        var message = Encoding.UTF8.GetBytes($"{ex.GetType().Name}: {ex.Message}");
        int width = error.GetLength(1);
        Buffer.BlockCopy(message, 0, error, row * width, Math.Min(message.Length, width));
    }
}
