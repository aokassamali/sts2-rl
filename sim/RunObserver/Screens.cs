// Adapted from https://github.com/hmty-CHEN/AlphaDefect-Public/tree/e7b9e721301563f6058285f637e0052b7708c17e/game-v0.111.0/engine/Sts2Headless
// Copyright (c) 2026 Qiyue Chen, MIT. See LICENSE-AlphaDefect.

using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Models.Monsters;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.TestSupport;
using MegaCrit.Sts2.Core.Runs;
using Sts2Headless;

// Keep AfterDeath's unsubscribe. Only the subsequent animation needs a room node.
[HarmonyPatch(typeof(SoulNexus), "AfterDeath")]
static class SoulNexusAnimation
{
    static IEnumerable<CodeInstruction> Transpiler(IEnumerable<CodeInstruction> instructions)
    {
        var remove = instructions.Single(i => i.operand is MethodInfo { Name: "remove_Died" });
        foreach (var instruction in instructions)
        {
            yield return instruction;
            if (instruction == remove) break;
        }
        yield return new CodeInstruction(OpCodes.Ret);
    }
}

// Trial uses IsMe only for clearing, adding and replacing portraits. The
// entrant roll, the verdict buttons and their consequences all run as usual.
[HarmonyPatch]
static class TrialPortraits
{
    static IEnumerable<MethodBase> TargetMethods()
    {
        yield return AccessTools.Method(typeof(Trial), "Accept");
        yield return AccessTools.Method(typeof(Trial), "AddVfxAnchoredToPortrait");
    }

    static bool HasPortrait(Player player) => false;
    static IEnumerable<CodeInstruction> Transpiler(IEnumerable<CodeInstruction> instructions) =>
        instructions.MethodReplacer(AccessTools.Method(typeof(LocalContext), "IsMe", [typeof(Player)]),
                                    AccessTools.Method(typeof(TrialPortraits), nameof(HasPortrait)));
}

// Double Down opens an abandon confirmation. Confirm like the server's
// policy (#252), using NAbandonRunConfirmPopup.OnYesButtonPressed's action.
[HarmonyPatch(typeof(Trial), "DoubleDown")]
static class ConfirmAbandon
{
    static bool Prefix(ref Task __result)
    {
        RunManager.Instance.Abandon();
        __result = Task.CompletedTask;
        return false;
    }
}

// Run's custom-event policy picks the first hidden cell in x,y order with
// the default big tool. CellClicked and CompleteMinigame own all rewards.
[HarmonyPatch(typeof(NCrystalSphereScreen), "ShowScreen")]
static class CrystalBoard
{
    static bool Prefix(CrystalSphereMinigame grid)
    {
        while (!grid.IsFinished)
        {
            var cell = grid.cells.Cast<CrystalSphereCell>().FirstOrDefault(c => c.IsHidden) ?? grid.cells[0, 0];
            grid.CellClicked(cell).GetAwaiter().GetResult();
        }
        return false;
    }
}

// The normal client passes canSkip to the choose-one screen and Cancelable
// to the grid's close button. ICardSelector receives neither. Scope the
// missing information to the command, including across async continuations.
[HarmonyPatch]
static class Selection
{
    readonly record struct Prompt(int? Minimum, bool Cancelable);
    static readonly AsyncLocal<Prompt> Current = new();
    public static bool CanCancel { get; private set; }
    public static int Minimum { get; private set; }

    static IEnumerable<MethodBase> TargetMethods() =>
        typeof(CardSelectCmd).GetMethods(BindingFlags.Public | BindingFlags.Static)
            .Where(m => m.Name == nameof(CardSelectCmd.FromChooseACardScreen) ||
                        m.GetParameters().Any(p => p.ParameterType == typeof(CardSelectorPrefs)));

    static void Prefix(MethodBase __originalMethod, object[] __args, out Prompt __state)
    {
        __state = Current.Value;
        int skip = Array.FindIndex(__originalMethod.GetParameters(), p => p.Name == "canSkip");
        Current.Value = skip >= 0 ? new((bool)__args[skip] ? 0 : 1, false)
            : new(null, __args.OfType<CardSelectorPrefs>().Single().Cancelable);
    }

    static void Finalizer(Prompt __state) => Current.Value = __state;

    [HarmonyPatch]
    static class Pick
    {
        static MethodBase TargetMethod() => AccessTools.Method(
            AccessTools.Inner(typeof(RunSimulator), "HeadlessCardSelector"), "GetSelectedCards");

        static void Prefix(ref int minSelect)
        {
            CanCancel = Current.Value.Cancelable;
            Minimum = Current.Value.Minimum ?? minSelect;
            // Prevent the CLI from automatically accepting a single cancelable card.
            minSelect = CanCancel ? 0 : Minimum;
        }
    }
}

// No potion use outside combat in Run's policy (the fake shop defaults
// to Leave). Keep the real target and effect available for a manual throw.
[HarmonyPatch(typeof(FoulPotion), "GetFoulPotionMerchantTarget")]
static class MerchantTarget
{
    static T StandIn<T>() where T : class
    {
        var node = (T)RuntimeHelpers.GetUninitializedObject(typeof(T));
        GC.SuppressFinalize(node);
        return node;
    }

    static bool Prefix(AbstractRoom room, ref (NMerchantButton?, Godot.Control?) __result)
    {
        bool shop = room is MerchantRoom || room is EventRoom { LocalMutableEvent: FakeMerchant { StartedFight: false } };
        __result = shop ? (StandIn<NMerchantButton>(), StandIn<Godot.Control>()) : (null, null);
        return false;
    }
}

[HarmonyPatch(typeof(FoulPotion), "OnUse")]
static class ThrowAtFakeMerchant
{
    static bool Prefix(FoulPotion __instance, ref Task __result)
    {
        if (CombatManager.Instance.IsInProgress ||
            __instance.Owner.RunState.CurrentRoom is not EventRoom { LocalMutableEvent: FakeMerchant merchant })
            return true;
        __result = merchant.FoulPotionThrown(__instance);
        return false;
    }
}

// Event rewards block inside ICardSelector. Combat rewards are held by
// the CLI before OnSelect. Expose the same generated buttons in both cases.
[HarmonyPatch]
static class RewardOptions
{
    static IReadOnlyList<CardRewardAlternative> offered = [];
    static CardReward? combat;
    static CardRewardAlternative? selected;

    static MethodBase TargetMethod() => AccessTools.Method(
        AccessTools.Inner(typeof(RunSimulator), "HeadlessCardSelector"), "GetSelectedCardReward");

    static void Prefix(IReadOnlyList<CardRewardAlternative> alternatives) => offered = alternatives;

    static void Postfix(ref CardRewardSelection __result)
    {
        if (selected == null) return;
        __result = new CardRewardSelection { alternative = selected };
        selected = null;
    }

    internal static void Show(Dictionary<string, object?> reply, CardReward? pending)
    {
        combat = pending;
        if (pending != null) offered = CardRewardAlternative.Generate(pending);
        reply["can_skip"] = offered.Any(a => a.OptionId == "Skip");
        reply["alternatives"] = offered.Where(a => a.OptionId != "Skip").Select(a => a.OptionId).ToArray();
    }

    internal static Dictionary<string, object?> Choose(RunSimulator cli, string key)
    {
        var choice = offered.Single(a => a.OptionId == key && key is "SACRIFICE" or "REROLL");
        var player = RunManager.Instance.DebugOnlyGetState()!.Players.Single();
        if (combat == null)
        {
            selected = choice;
            // Wake GetSelectedCardReward. Postfix supplies the actual alternative.
            return (Dictionary<string, object?>)AccessTools.Method(typeof(RunSimulator), "DoSkipCardReward")
                .Invoke(cli, [player])!;
        }
        choice.OnSelect().GetAwaiter().GetResult();
        // Reroll repopulates this reward. Sacrifice finishes it with no card.
        if (key == "SACRIFICE")
            return (Dictionary<string, object?>)AccessTools.Method(typeof(RunSimulator), "DoSkipCardReward")
                .Invoke(cli, [player])!;
        return (Dictionary<string, object?>)AccessTools.Method(typeof(RunSimulator), "DetectDecisionPoint")
            .Invoke(cli, null)!;
    }
}
