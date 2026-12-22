using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Hooks;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.MonsterMoves.Intents;
using Sts2Sim.Core.Runs;
using Sts2Sim.Core.ValueProps;

static class CombatView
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
}
