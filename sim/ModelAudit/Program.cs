// Run from third_party/sts2-cli. Each invocation reads just one database.
using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;
using Game = MegaCrit.Sts2.Core.Models;
using Sim = Sts2Sim.Core.Models;
using Sts2Headless;
using Sts2Sim.Core.Content;
using Sts2Sim.Core.Models.Cards;
using Sts2Sim.Core.Models.CardPools;
using Sts2Sim.Core.Models.RelicPools;
using Sts2Sim.Core.Models.PotionPools;

if (args is ["game"])
{
    string bin = Path.GetFullPath("src/Sts2Headless/bin/Debug/net9.0");
    AppContext.SetData("APP_CONTEXT_BASE_DIRECTORY", bin + "/");
    AssemblyLoadContext.Default.Resolving += (ctx, name) =>
    {
        foreach (string dir in new[] { bin, Path.GetFullPath("lib") })
        {
            string path = Path.Combine(dir, name.Name + ".dll");
            if (File.Exists(path)) return ctx.LoadFromAssemblyPath(path);
        }
        return null;
    };
    var output = Console.Out;
    Console.SetOut(Console.Error);  // The runtime can print diagnostics when loading sts2.dll.
    GameModels(output);
}
else if (args is ["sim"]) SimModels();
else throw new ArgumentException("Expected game or sim");

static string[] Names<T>(IEnumerable<T> xs) => xs.Select(x => x!.ToString()!).Order().ToArray();

static void GameModels(TextWriter output)
{
    typeof(RunSimulator).GetMethod("EnsureModelDbInitialized", BindingFlags.Static | BindingFlags.NonPublic)!
        .Invoke(null, null);

    object Face(Game.CardModel c) => new
    {
        type = c.Type.ToString(), target = c.TargetType.ToString(), rarity = c.Rarity.ToString(),
        maxUpgrade = c.MaxUpgradeLevel, tags = Names(c.Tags), keywords = Names(c.Keywords),
        canonical = c.EnergyCost.Canonical, cost = c.EnergyCost.GetResolved(), x = c.EnergyCost.CostsX,
        stars = c.BaseStarCost, starX = c.HasStarCostX,
        values = c.DynamicVars.Values.ToDictionary(v => v.Name, v => v.BaseValue)
    };

    object Card(Game.CardModel model)
    {
        var card = model.IsMutable ? model : model.ToMutable();
        var basic = Face(card);
        if (card.IsUpgradable)
        {
            card.UpgradeInternal();
            card.FinalizeUpgradeInternal();
        }
        return new { basic, upgrade = card.IsUpgraded ? Face(card) : null,
            pools = Names(Game.ModelDb.AllCardPools.Where(p => p.AllCards.Contains(model)).Select(p => p.GetType().Name)) };
    }

    var models = Game.ModelDb.All.ToList();
    var variants = new[] { "Attack", "Skill", "Power" }.ToDictionary(name => name, name =>
    {
        var c = (Game.Cards.MadScience)models.OfType<Game.Cards.MadScience>().Single().ToMutable();
        c.TinkerTimeType = Enum.Parse<MegaCrit.Sts2.Core.Entities.Cards.CardType>(name);
        return Card(c);
    });
    Console.SetOut(output);
    Console.WriteLine(JsonSerializer.Serialize(new
    {
        variants,
        cards = models.OfType<Game.CardModel>().ToDictionary(c => c.Id.Entry, Card),
        relics = models.OfType<Game.RelicModel>().ToDictionary(r => r.Id.Entry, r => new
        {
            rarity = r.Rarity.ToString(),
            pools = Names(Game.ModelDb.AllRelicPools.Where(p => p.AllRelics.Contains(r)).Select(p => p.GetType().Name))
        }),
        potions = models.OfType<Game.PotionModel>().ToDictionary(t => t.Id.Entry, t => new
        {
            rarity = t.Rarity.ToString(), target = t.TargetType.ToString(), usage = t.Usage.ToString(),
            pools = Names(Game.ModelDb.AllPotionPools.Where(p => p.AllPotions.Contains(t)).Select(p => p.GetType().Name))
        })
    }));
}

static void SimModels()
{
    Sim.ModelDb.Init(ContentRegistry.AllTypes);
    var types = typeof(Sim.AbstractModel).Assembly.GetTypes().Where(t => !t.IsAbstract).ToList();

    IEnumerable<T> All<T>() where T : Sim.AbstractModel
    {
        var models = Sim.ModelDb.All<T>().ToArray();
        foreach (var type in types.Where(t => t.IsSubclassOf(typeof(T))))
            if (!models.Any(m => m.GetType() == type))
                throw new InvalidOperationException("Unregistered " + type.Name);
        return models;
    }

    T[] Pools<T>() => types.Where(t => t.IsSubclassOf(typeof(T)))
        .Select(t => (T)Activator.CreateInstance(t, nonPublic: true)!).ToArray();
    var cardPools = Pools<CardPoolModel>();
    var relicPools = Pools<RelicPoolModel>();
    var potionPools = Pools<PotionPoolModel>();

    object Face(Sim.CardModel c) => new
    {
        type = c.Type.ToString(), target = c.TargetType.ToString(), rarity = c.Rarity.ToString(),
        maxUpgrade = c.MaxUpgradeLevel, tags = Names(c.Tags), keywords = Names(c.Keywords),
        canonical = c.CanonicalEnergyCostValue, cost = Math.Max(0, c.LocalEnergyCost), x = c.CostsXEnergy, stars = c.LocalStarCost, starX = c.CostsXStar,
        values = CardFaceBaseValues.Keys.ToDictionary(k => k, k => CardFaceBaseValues.Get(c, k)),
        // Extra named variables are often implemented as private fields (e.g. Bash._vulnerable).
        fields = c.GetType().GetFields(BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public |
                BindingFlags.NonPublic | BindingFlags.DeclaredOnly)
            .Where(f => f.FieldType == typeof(int) || f.FieldType == typeof(decimal) || f.FieldType == typeof(float))
            .ToDictionary(f => f.Name, f => f.GetValue(c))
    };

    object Card(Sim.CardModel model)
    {
        var card = (Sim.CardModel)model.MutableClone();
        var basic = Face(card);
        if (card.IsUpgradable) card.Upgrade();
        return new { basic, upgrade = card.IsUpgraded ? Face(card) : null,
            pools = Names(cardPools.Where(p => p.AllCards.Contains(model)).Select(p => p.GetType().Name)) };
    }

    Console.WriteLine(JsonSerializer.Serialize(new
    {
        variants = new[] { "Attack", "Skill", "Power" }.ToDictionary(name => name, name =>
        {
            var c = (MadScience)Sim.ModelDb.Card<MadScience>().MutableClone();
            c.Configure(Enum.Parse<Sts2Sim.Core.Entities.Cards.CardType>(name), MadScienceRider.None);
            return Card(c);
        }),
        cards = All<Sim.CardModel>().ToDictionary(c => c.Id.Entry, Card),
        relics = All<Sim.RelicModel>().ToDictionary(r => r.Id.Entry, r => new
        {
            rarity = r.Rarity.ToString(),
            pools = Names(relicPools.Where(p => p.AllRelics.Contains(r)).Select(p => p.GetType().Name))
        }),
        potions = All<Sim.PotionModel>().ToDictionary(t => t.Id.Entry, t => new
        {
            rarity = t.Rarity.ToString(), target = t.TargetType.ToString(), usage = t.Usage.ToString(),
            pools = Names(potionPools.Where(p => p.AllPotions.Contains(t)).Select(p => p.GetType().Name))
        })
    }));
}
