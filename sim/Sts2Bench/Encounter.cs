using System.Runtime.CompilerServices;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Content;
using Sts2Sim.Core.Content.Acts;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

sealed record Encounter(string Id, RoomType Type, RunState Template)
{
    public static IEnumerable<Encounter> Find(string id, bool withPlayer = true)
    {
        foreach (ActDefinition act in new ActDefinition[] { new Overgrowth(), new Underdocks() })
        {
            RunState? template = null;
            foreach (var (type, pool) in new[]
            {
                (RoomType.Monster, act.MonsterEncounterCandidates),
                (RoomType.Elite, act.EliteEncounterCandidates),
                (RoomType.Boss, act.BossEncounterCandidates)
            })
            foreach (var definition in pool)
            {
                if (id != "ALL" && id != definition.IdEntry) continue;
                // Generate one map per act. Only reseeded copies enter combat.
                if (template is null)
                {
                    template = new RunState("Sts2Bench", act, ascensionLevel: 0);
                    if (withPlayer)
                        template.AddPlayer(Player.CreateForNewRun(ModelDb.Character<Ironclad>(), template));
                }
                yield return new Encounter(definition.IdEntry, type, template);
            }
        }
    }

    public static ActDefinition[] LaterActs() => [new Hive(), new Glory()];

    public static IEnumerable<string> Names(ActDefinition act) =>
        act.MonsterEncounterCandidates.Concat(act.EliteEncounterCandidates)
            .Concat(act.BossEncounterCandidates).Select(e => e.IdEntry).Order(StringComparer.Ordinal);

    public CombatRoom CreateRoom(RunState run, ICardSelectionDecisionSource choices)
    {
        SetInjectedEncounterForTransplant(run, Type, Id);
        var room = (CombatRoom)RoomFactory.CreateRoom(run, Type);
        ConfigureCardSelectionSource(run, choices);
        ConfigureCardSelectionSource(room, choices);
        return room;
    }

    // The pinned RunDriver.RunOneInjectedCombatAsync uses these internal entry points.
    // Keep the engine's encounter slots and opening choices, but stop before generating rewards.
    [UnsafeAccessor(UnsafeAccessorKind.Method)]
    private static extern void SetInjectedEncounterForTransplant(RunState run, RoomType type, string id);

    [UnsafeAccessor(UnsafeAccessorKind.Method)]
    private static extern void ConfigureCardSelectionSource(CombatRoom room, ICardSelectionDecisionSource source);

    [UnsafeAccessor(UnsafeAccessorKind.Method)]
    private static extern void ConfigureCardSelectionSource(RunState run, ICardSelectionDecisionSource source);
}
