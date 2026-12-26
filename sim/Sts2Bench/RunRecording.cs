using System.Text.Json;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

sealed class RunRecording
{
    public static readonly JsonSerializerOptions Format = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    public sealed record Button(string Key, Dictionary<string, string>? Items = null);
    public sealed record Combat(int Act, int Floor, string Kind, string? Boss, int[] Enemies, int HpBefore,
        int Turns, bool Won, string? Killer)
    {
        public int? HpAfter { get; set; }
    }

    public object? View { get; private set; }
    public Dictionary<int, Button>? Buttons { get; set; }
    public int[]? Columns { get; set; }
    public string? Source { get; set; }
    public List<Combat> Fights { get; } = [];
    public object? Final { get; private set; }
    private int entryHp;
    private int[]? opening;

    public void Clear()
    {
        View = null;
        Buttons = null;
        Columns = null;
        Source = null;
        Fights.Clear();
        Final = null;
    }

    private static int[][] Deck(Player player) => player.Deck.Cards
        .Select(c => new[] { Catalog.Card[c.Id], c.CurrentUpgradeLevel }).ToArray();

    private static int[] Enemies(CombatState state) =>
        state.SpawnedEnemies.Select(e => Catalog.Enemy[e.Monster!.Id]).ToArray();

    public void Observe(RunState run, Player player, ChoiceKind kind)
    {
        if (run.CurrentRoom is CombatRoom room && kind is ChoiceKind.Fight or ChoiceKind.CardPick
            && (room.Engine.IsInProgress || room.Engine.IsStarting))
            opening ??= Enemies(room.Engine.State);
        View = new
        {
            deck = Deck(player),
            room = (run.CurrentRoom?.RoomType ?? RoomType.Map).ToString(),
            costs = player.PlayerCombatState?.Hand.Cards
                .Select(c => c.CostsXEnergy ? "X" : c.CanonicalEnergyCostValue < 0 ? "—" : null).ToArray(),
        };
    }

    public void EnterRoom(Player player)
    {
        AfterCombat(player);
        entryHp = player.Creature.CurrentHp;
    }

    public void CompleteCombat(RunState run, Player player, CombatState state)
    {
        var room = (CombatRoom)run.CurrentRoom!;
        var fatal = state.DamageHistory.Entries.LastOrDefault(d =>
            d.Receiver == player.Creature && d.Result.WasTargetKilled);
        Fights.Add(new Combat(run.CurrentActIndex + 1, run.TotalFloor, room.RoomType.ToString(),
            room.RoomType == RoomType.Boss ? room.Encounter!.IdEntry : null, opening ?? Enemies(state),
            entryHp, state.RoundNumber, room.Engine.Won,
            fatal?.Dealer?.Monster?.Id.ToString() ?? fatal?.CardSource?.Id.ToString()));
        opening = null;
    }

    public void AfterCombat(Player player)
    {
        if (Fights.Count > 0) Fights[^1].HpAfter ??= player.Creature.CurrentHp;
    }

    public void Finish(Player player, Dictionary<int, string> path)
    {
        Final = new
        {
            path,
            gold = player.Gold,
            deck = Deck(player),
            relics = player.Relics.Select(r => Catalog.Runs.Relic[r.Id]).ToArray(),
            potions = player.PotionSlots.Where(p => p != null).Select(p => Catalog.Runs.Potion[p!.Id]).ToArray(),
        };
    }
}
