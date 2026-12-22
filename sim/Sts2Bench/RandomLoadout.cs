using System.Collections.Concurrent;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.CardPools;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Models.Relics;
using Sts2Sim.Core.Random;

static class RandomLoadout
{
    private static readonly CardModel[] AllCards = ModelDb.Character<Ironclad>().CardPool.AllCards
        .Concat(ColorlessCardPool.Instance.AllCards).DistinctBy(c => c.Id).ToArray();
    public static readonly CardModel[] Cards = AllCards.Where(c => !c.IsMultiplayerOnly).ToArray();
    public static readonly CardModel[] MultiplayerOnly = AllCards.Where(c => c.IsMultiplayerOnly).ToArray();
    public static readonly RelicModel[] Relics = ModelDb.All<RelicModel>().Where(r => r is not BurningBlood).ToArray();
    public static readonly PotionModel[] Potions = ModelDb.All<PotionModel>().ToArray();

    public static void Add(Player player, string encounter, Coverage? coverage)
    {
        // Vary the inventory across encounters, keeping single-encounter replays reproducible.
        var rng = new Rng(player.RunState.Rng.Seed, $"sts2bench_loadout/{encounter}");
        var cards = Sample(Cards, 10, rng);
        int upgrades = rng.NextInt(1, cards.Length);
        foreach (var card in cards)
        {
            card.AssignOwner(player);
            card.FloorAddedToDeck = 1;
            if (card.IsUpgradable && upgrades > 0)
            {
                card.Upgrade();
                upgrades--;
            }
            player.Deck.AddInternal(card);
            coverage?.Added(card);
        }

        // Equip an existing inventory, without triggering shop/event pickup rewards.
        foreach (var relic in Sample(Relics, 5, rng))
        {
            relic.AssignOwner(player);
            player.AddRelicInternal(relic);
            coverage?.Added(relic);
        }
        foreach (var potion in Sample(Potions, rng.NextInt(3), rng))
        {
            player.AddPotionInternal(potion);
            coverage?.Added(potion);
        }
    }

    private static T[] Sample<T>(T[] pool, int count, Rng rng) where T : AbstractModel
    {
        var copy = pool.ToArray();
        rng.Shuffle(copy);
        return copy.Take(count).Select(model => (T)model.MutableClone()).ToArray();
    }
}

// Only observed during randomized checks. Do not subscribe to ExecutionFinished:
// a subscriber would force the optimized dispatcher to retain neutral calls.
sealed class Coverage
{
    private readonly ConcurrentDictionary<ModelId, byte> added = new(), used = new();
    public void Added(AbstractModel model) => added.TryAdd(model.Id, 0);
    public void Used(AbstractModel model) => used.TryAdd(model.Id, 0);

    public void Print()
    {
        Console.WriteLine($"excluded_multiplayer_cards={Names(RandomLoadout.MultiplayerOnly)}");
        PrintPool("cards", RandomLoadout.Cards);
        PrintPool("relics", RandomLoadout.Relics);
        PrintPool("potions", RandomLoadout.Potions);
        Console.WriteLine($"never_manually_played={Names(RandomLoadout.Cards.Where(c => !used.ContainsKey(c.Id)))}");
        Console.WriteLine($"never_used_potions={Names(RandomLoadout.Potions.Where(p => !used.ContainsKey(p.Id)))}");
    }

    private void PrintPool(string label, AbstractModel[] pool)
    {
        var missed = pool.Where(m => !added.ContainsKey(m.Id)).ToArray();
        Console.WriteLine($"{label}_added={pool.Length - missed.Length}/{pool.Length} never_added={Names(missed)}");
    }

    private static string Names(IEnumerable<AbstractModel> models) =>
        string.Join(",", models.Select(m => m.Id.Entry).Order(StringComparer.Ordinal).DefaultIfEmpty("none"));
}
