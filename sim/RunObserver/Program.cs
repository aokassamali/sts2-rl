// Adapted from https://github.com/hmty-CHEN/AlphaDefect-Public/tree/e7b9e721301563f6058285f637e0052b7708c17e/game-v0.111.0/engine/Sts2Headless
// Copyright (c) 2026 Qiyue Chen, MIT. See LICENSE-AlphaDefect.

// Use the installed CLI's command handler unchanged. PlayerSummary omits relic
// badges, empty potion slots and a few other visible fields needed for replay.
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.Audio.Debug;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Models.Monsters;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Nodes.Audio;
using MegaCrit.Sts2.Core.Nodes.Screens.Capstones;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.TestSupport;
using MegaCrit.Sts2.Core.Unlocks;
using Sts2Headless;

string bin = Path.GetFullPath("src/Sts2Headless/bin/Debug/net9.0");
AppContext.SetData("APP_CONTEXT_BASE_DIRECTORY", bin + "/"); // CLI localization
AssemblyLoadContext.Default.Resolving += (ctx, name) =>
{
    foreach (string dir in new[] { bin, Path.GetFullPath("lib") })
    {
        string path = Path.Combine(dir, name.Name + ".dll");
        if (File.Exists(path)) return ctx.LoadFromAssemblyPath(path);
    }
    return null;
};
Serve();

static void Serve()
{
    // Preserve the underlying cause of a CLI timeout even when the action
    // executor catches the exception and the only reply is a timeout.
    string? missing = null;
    AppDomain.CurrentDomain.FirstChanceException += (_, e) =>
    {
        if (e.Exception is MissingMemberException or NullReferenceException or TypeLoadException ||
            e.Exception is NotSupportedException && e.Exception.Message.StartsWith("Headless"))
            missing ??= e.Exception.ToString();
    };
    new Harmony("sts2rl.compare_runs").PatchAll(typeof(SeededActs).Assembly);
    var cli = new RunSimulator();
    var handle = typeof(RunSimulator).Assembly.EntryPoint!.DeclaringType!
        .GetMethod("HandleCommand", BindingFlags.NonPublic | BindingFlags.Static)!;
    Console.WriteLine("{\"type\":\"ready\"}");
    while (Console.ReadLine() is { } line)
    {
        try
        {
            var command = JsonSerializer.Deserialize<JsonElement>(line);
            var reply = command.GetProperty("cmd").GetString() switch
            {
                "treasure" => OpenChest.Choose(cli, command.GetProperty("index").GetInt32()),
                "alternative" => RewardOptions.Choose(cli, command.GetProperty("key").GetString()!),
                _ => (Dictionary<string, object?>)handle.Invoke(null, [cli, command])!
            };
            // Resolve pending rewards (e.g. Dream Catcher) before leaving.
            if (reply.GetValueOrDefault("decision") as string == "map_select")
            {
                var selector = AccessTools.Field(typeof(RunSimulator), "_cardSelector").GetValue(cli)!;
                if ((bool)AccessTools.Property(selector.GetType(), "HasPendingReward").GetValue(selector)!)
                    reply = (Dictionary<string, object?>)AccessTools.Method(typeof(RunSimulator),
                        "DetectDecisionPoint").Invoke(cli, null)!;
            }
            // EnterAct opens the map in Acts 2 and 3. The only legal
            // destination is the Ancient. The CLI also lists its children.
            if (reply.GetValueOrDefault("decision") as string == "map_select" &&
                RunManager.Instance.DebugOnlyGetState() is { CurrentMapCoord: null, CurrentActIndex: > 0 } run)
            {
                var start = run.Map.StartingMapPoint.coord;
                var args = new Dictionary<string, object?> { ["col"] = (int)start.col, ["row"] = (int)start.row };
                reply = (Dictionary<string, object?>)AccessTools.Method(typeof(RunSimulator), "DoMapSelect")
                    .Invoke(cli, [run.Players[0], args])!;
            }
            if (reply.ContainsKey("player") && !Equals(reply["type"], "error"))
                Observe(cli, reply);
            if (missing != null) throw new InvalidOperationException(missing);
            Console.WriteLine(JsonSerializer.Serialize(reply));
        }
        catch (Exception ex)
        {
            Console.WriteLine(JsonSerializer.Serialize(new { type = "error", message = ex.ToString() }));
            return;
        }
    }
}

static void Observe(RunSimulator cli, Dictionary<string, object?> reply)
{
    object? Field(string name) => typeof(RunSimulator)
        .GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(cli);
    var run = RunManager.Instance.DebugOnlyGetState()!;
    var p = run.Players[0];
    reply["room"] = run.CurrentMapPointHistoryEntry?.Rooms.FirstOrDefault()?.RoomType.ToString();
    var hero = (Dictionary<string, object?>)reply["player"]!;
    var decision = reply.GetValueOrDefault("decision") as string;
    if (reply.GetValueOrDefault("context") is Dictionary<string, object?> context)
    {
        context["floor"] = run.TotalFloor; // RunContext uses ActFloor, which resets after each boss.
        bool won = decision == "game_over" ? Equals(reply["victory"], true)
            : run.CurrentRoom is CombatRoom { RoomType: RoomType.Boss } && !CombatManager.Instance.IsInProgress;
        context["bosses_beaten"] = run.CurrentActIndex + (won ? 1 : 0);
    }
    hero["relics"] = p.Relics.Select(r => new
    {
        id = r.Id.Entry, counter = r.IsUsedUp ? -1 : r.ShowCounter ? r.DisplayAmount : 0
    });
    hero["potion_slots"] = p.PotionSlots.Count;
    var potions = (List<Dictionary<string, object?>>)hero["potions"]!;
    foreach (var (item, potion) in potions.Zip(p.Potions))
    {
        item["id"] = potion.Id.Entry;
        item["slot"] = p.GetPotionSlotIndex(potion);
        item["usable"] = p.CanUseOrRemovePotions && potion.Usage != PotionUsage.Automatic
            && potion.PassesCustomUsabilityCheck;
    }
    hero["power_ids"] = p.Creature.Powers.Select(power => power.Id.Entry);
    var deck = (List<Dictionary<string, object?>>)hero["deck"]!;
    foreach (var (item, card) in deck.Zip(p.Deck.Cards))
    {
        item["removable"] = card.IsRemovable;
        item["upgradable"] = card.IsUpgradable;
        item["target_type"] = card.TargetType.ToString();
        item["enchantment_id"] = card.Enchantment?.Id.Entry;
    }
    // MapSelectState only lists children. Use the same travel query as
    // NMapScreen, including Winged Boots. The boss is outside the row grid
    // and has a separate button, already included in the CLI's children.
    if (decision == "map_select" && run.CurrentMapCoord is { } pos && pos.row + 1 < run.Map.GetRowCount())
    {
        reply["choices"] = MapTravel.GetTravelablePointsFrom(run, run.Map.GetPoint(pos)!)
            .Select(point => new { col = (int)point.coord.col, row = (int)point.coord.row,
                type = point.PointType.ToString() });
    }
    if (decision == "card_select")
    {
        var selector = Field("_cardSelector")!;
        var cards = (List<CardModel>)selector.GetType().GetProperty("PendingOptions")!.GetValue(selector)!;
        reply["cancelable"] = Selection.CanCancel;
        reply["min_select"] = Math.Min(Selection.Minimum, cards.Count);
        var inDeck = p.Deck.Cards.ToList();
        var inHand = p.PlayerCombatState?.Hand.Cards.ToList();
        foreach (var (item, card) in Items(reply, "cards").Zip(cards))
        {
            Card(item, card);
            item["deck_index"] = inDeck.IndexOf(card);
            item["hand_index"] = inHand?.IndexOf(card) ?? -1;
        }
    }
    if (run.CurrentRoom is EventRoom)
    {
        var ev = RunManager.Instance.EventSynchronizer.GetLocalEvent();
        reply["event"] = ev?.Id.Entry;
        if (decision == "event_choice")
            foreach (var (item, opt) in Items(reply, "options").Zip(ev!.CurrentOptions))
            {
                item["relic"] = opt.Relic?.Id.Entry;
                if (ev is AncientEventModel && opt.Relic != null)
                    item["relic_class"] = opt.Relic.GetType().Name;
                if (ev is SlipperyBridge && opt.TextKey!.EndsWith(".OVERCOME", StringComparison.Ordinal))
                {
                    // RandomCard.BaseValue is zero, even when the button names another card.
                    var card = (CardModel)AccessTools.Property(typeof(SlipperyBridge), "RandomCardToLose")
                        .GetValue(ev)!;
                    item["deck_index"] = p.Deck.Cards.ToList().IndexOf(card);
                }
                if (ev is WelcomeToWongos && opt.TextKey!.EndsWith(".FEATURED_ITEM", StringComparison.Ordinal))
                    item["relic"] = ((RelicModel)AccessTools.Property(typeof(WelcomeToWongos), "FeaturedItem")
                        .GetValue(ev)!).Id.Entry;
                if (ev is TheFutureOfPotions)
                {
                    // The trade is in this button's localization arguments, not the event's DynamicVars.
                    var vars = opt.Description!.Variables;
                    item["potion"] = ((string)vars["Potion"]).Split('.')[0];
                    item["card_type"] = ((string)vars["Type"]).Split('.')[1];
                }
            }
    }
    if (run.CurrentRoom is CombatRoom room)
    {
        reply["encounter"] = room.Encounter.Id.Entry;
        if (CombatManager.Instance.IsInProgress)
        {
            var combat = CombatManager.Instance.DebugOnlyGetState()!;
            if (decision == "card_select")
            {
                // The selection prompt normally omits the underlying fight.
                var view = (Dictionary<string, object?>)typeof(RunSimulator)
                    .GetMethod("CombatPlayState", BindingFlags.NonPublic | BindingFlags.Instance)!
                    .Invoke(cli, [p])!;
                foreach (string key in new[] { "round", "energy", "max_energy", "hand", "enemies",
                    "player_powers", "draw_pile_count", "discard_pile_count" })
                    reply[key] = view[key];
            }
            foreach (var (item, card) in Items(reply, "hand").Zip(p.PlayerCombatState!.Hand.Cards))
                item["enchantment_id"] = card.Enchantment?.Id.Entry;
            reply["exhaust_pile_count"] = p.PlayerCombatState!.ExhaustPile.Cards.Count;
            reply["hittable"] = combat.Enemies.Where(e => e.IsAlive).Select(e => combat.HittableEnemies.Contains(e));
        }
    }
    if (decision == "shop")
    {
        var shop = ((MerchantRoom)run.CurrentRoom!).GetLocalInventory()!;
        if (shop.CardRemovalEntry?.IsStocked != true) reply["card_removal_cost"] = null;
        foreach (var (item, entry) in Items(reply, "cards").Zip(shop.CardEntries))
            if (entry.IsStocked) Card(item, entry.CreationResult!.Card);
        foreach (var (item, entry) in Items(reply, "relics").Zip(shop.RelicEntries))
            if (entry.IsStocked) item["id"] = entry.Model!.Id.Entry;
        foreach (var (item, entry) in Items(reply, "potions").Zip(shop.PotionEntries))
            if (entry.IsStocked) item["id"] = entry.Model!.Id.Entry;
    }
    if (decision == "card_reward")
    {
        var selector = Field("_cardSelector")!;
        var pending = selector.GetType().GetProperty("PendingRewardCards")!.GetValue(selector);
        var combat = Field("_pendingCardReward") as CardReward;
        var cards = pending is List<CardCreationResult> reward ? reward.Select(c => c.Card) : combat!.Cards;
        RewardOptions.Show(reply, pending == null ? combat : null);
        foreach (var (item, card) in Items(reply, "cards").Zip(cards)) Card(item, card);
    }
    if (decision == "bundle_select")
    {
        var bundles = (IReadOnlyList<IReadOnlyList<CardModel>>)Field("_pendingBundles")!;
        foreach (var (item, bundle) in Items(reply, "bundles").Zip(bundles))
            foreach (var (option, card) in Items(item, "cards").Zip(bundle)) Card(option, card);
    }
}

static IEnumerable<Dictionary<string, object?>> Items(Dictionary<string, object?> reply, string key) =>
    (IEnumerable<Dictionary<string, object?>>)reply[key]!;

static void Card(Dictionary<string, object?> item, CardModel card)
{
    item["id"] = card.Id.ToString();
    item["upgraded"] = card.IsUpgraded;
    item["enchantment"] = card.Enchantment?.Id.Entry;
    item["enchantment_amount"] = card.Enchantment?.Amount;
    item["target_type"] = card.TargetType.ToString();
}

// StartRun omits acts, which makes CreateForTest use GetDefaultList (always
// Overgrowth). Mirror StartRunLobby.BeginRunLocally for an unlocked solo game.
// CreateForTest itself calls ToMutable on each canonical act, just like NGame.
[HarmonyPatch(typeof(RunState), nameof(RunState.CreateForTest))]
static class SeededActs
{
    static void Prefix(ref IReadOnlyList<ActModel>? acts, string seed)
    {
        if (acts != null) return;
        var rng = new Rng(StringHelper.GetDeterministicHashCode(seed), "act_selection");
        acts = ActModel.GetRandomList(rng, UnlockState.all, isMultiplayer: false).ToList();
    }
}

// Replace just the TestMode read in each method. Never toggle the global
// flag across a callback, including the reward generation hooks.
[HarmonyPatch]
static class NormalContent
{
    static IEnumerable<MethodBase> TargetMethods()
    {
        yield return AccessTools.Method(typeof(MerchantPotionEntry), "CalcCost");
        yield return AccessTools.Method(typeof(MerchantRoom), "Exit");
        yield return AccessTools.Method(typeof(Cauldron), "GenerateRewards");
        yield return AccessTools.Method(typeof(CallingBell), "GenerateRewards");
    }

    static IEnumerable<CodeInstruction> Transpiler(IEnumerable<CodeInstruction> instructions, MethodBase original)
    {
        int found = 0;
        foreach (var instruction in instructions)
        {
            if (instruction.operand is MethodInfo m && m.DeclaringType == typeof(TestMode)
                && m.Name is "get_IsOff" or "get_IsOn")
            {
                instruction.opcode = m.Name == "get_IsOff" ? OpCodes.Ldc_I4_1 : OpCodes.Ldc_I4_0;
                instruction.operand = null;
                found++;
            }
            yield return instruction;
        }
        if (found != 1) throw new InvalidOperationException($"Unexpected TestMode checks in {original}");
    }
}

// DetectPostCombatState manually generates rewards. As in OfferRoomEndRewards,
// run the hook once, after generation and before collecting anything.
[HarmonyPatch(typeof(RunSimulator), "DetectPostCombatState")]
static class CombatRewards
{
    static IEnumerable<CodeInstruction> Transpiler(IEnumerable<CodeInstruction> instructions)
    {
        var generate = AccessTools.Method(typeof(RewardsSet), nameof(RewardsSet.GenerateWithoutOffering));
        return instructions.MethodReplacer(generate, AccessTools.Method(typeof(CombatRewards), nameof(Generate)));
    }

    // The last boss ends the comparison before generating its rewards.
    static bool Prefix(RunSimulator __instance, CombatRoom combatRoom, ref Dictionary<string, object?> __result)
    {
        if (combatRoom.RoomType != RoomType.Boss || RunManager.Instance.DebugOnlyGetState()!.CurrentActIndex < 2)
            return true;
        __result = (Dictionary<string, object?>)AccessTools.Method(typeof(RunSimulator), "GameOverState")
            .Invoke(__instance, [true])!;
        return false;
    }

    static async Task Generate(RewardsSet rewards)
    {
        await rewards.GenerateWithoutOffering();
        var run = RunManager.Instance.DebugOnlyGetState()!;
        await Hook.BeforeCombatRewardOffered(rewards, run, (CombatRoom)run.CurrentRoom!);
    }
}

// AncientEventModel.BeforeEventStarted calls CreatureCmd.Heal. The CLI's
// extra direct HP write on the preceding map would bypass the native hooks.
[HarmonyPatch(typeof(RunSimulator), "HealBetweenActs")]
static class AncientHeal
{
    static bool Prefix() => false;
}

// The CLI queues just the first card offer. Keep the rest of the same set
// available after either taking or skipping a card.
[HarmonyPatch(typeof(RunSimulator), "DetectDecisionPoint")]
static class NextReward
{
    static void Prefix(ref CardReward? ____pendingCardReward, List<Reward>? ____pendingRewards)
    {
        if (____pendingCardReward != null || ____pendingRewards == null) return;
        var next = ____pendingRewards.OfType<CardReward>().Skip(1).FirstOrDefault();
        if (next == null) return;
        ____pendingRewards.Remove(next);
        ____pendingCardReward = next;
    }
}

// The CLI picks relic zero without asking. Pause after NTreasureRoom's gold
// payment, then let the CLI perform the requested pick, including a skip.
[HarmonyPatch(typeof(RunSimulator), "DetectDecisionPoint")]
static class OpenChest
{
    internal static TreasureRoom? Paid;
    internal static Task<int>? Gold;
    internal static int? Pick;

    static IEnumerable<CodeInstruction> Transpiler(IEnumerable<CodeInstruction> instructions) =>
        instructions.MethodReplacer(AccessTools.Method(typeof(RunSimulator), "TreasureState"),
                                    AccessTools.Method(typeof(OpenChest), nameof(Offer)));

    static Dictionary<string, object?> Offer(RunSimulator cli, TreasureRoom treasureRoom)
    {
        var offered = RunManager.Instance.TreasureRoomRelicSynchronizer.CurrentRelics;
        if (offered is not { Count: > 0 })
            return (Dictionary<string, object?>)AccessTools.Method(typeof(RunSimulator), "TreasureState")
                .Invoke(cli, [treasureRoom])!;
        Gold = treasureRoom.DoNormalRewards();
        Gold.GetAwaiter().GetResult();
        Paid = treasureRoom;
        var player = RunManager.Instance.DebugOnlyGetState()!.Players[0];
        return new()
        {
            ["type"] = "decision", ["decision"] = "treasure",
            ["context"] = AccessTools.Method(typeof(RunSimulator), "RunContext").Invoke(cli, null),
            ["player"] = AccessTools.Method(typeof(RunSimulator), "PlayerSummary").Invoke(cli, [player]),
            ["relics"] = offered.Select(r => r.Id.Entry)
        };
    }

    internal static Dictionary<string, object?> Choose(RunSimulator cli, int index)
    {
        var room = RunManager.Instance.DebugOnlyGetState()!.CurrentRoom;
        if (room != Paid || index < -1 || index >= RunManager.Instance.TreasureRoomRelicSynchronizer.CurrentRelics!.Count)
            throw new InvalidOperationException("Invalid treasure choice");
        Pick = index < 0 ? null : index; // SkipRelicLocally calls PickRelicLocally(null).
        return (Dictionary<string, object?>)AccessTools.Method(typeof(RunSimulator), "TreasureState")
            .Invoke(cli, [room])!;
    }
}

[HarmonyPatch(typeof(TreasureRoomRelicSynchronizer), "PickRelicLocally")]
static class TreasureChoice
{
    static void Prefix(ref int? index) => index = OpenChest.Pick;
}

[HarmonyPatch(typeof(TreasureRoom), nameof(TreasureRoom.DoNormalRewards))]
static class AlreadyPaid
{
    static bool Prefix(TreasureRoom __instance, ref Task<int> __result)
    {
        if (__instance != OpenChest.Paid) return true;
        __result = OpenChest.Gold!;
        return false;
    }
}

// NMerchantInventory normally marks the service spent after a successful removal.
[HarmonyPatch(typeof(MerchantCardRemovalEntry), "OnTryPurchase",
    [typeof(MerchantInventory), typeof(bool), typeof(bool)])]
static class SpendRemoval
{
    static async Task<(bool, int)> Postfix(Task<(bool, int)> __result, MerchantCardRemovalEntry __instance)
    {
        var purchase = await __result;
        if (purchase.Item1) __instance.SetUsed();
        return purchase;
    }
}

// These events dereference UI singletons even in TestMode. Remove only the
// audio and shake calls from their async bodies. Keep argument evaluation,
// waits, RNG and gameplay intact. Play returns an unused sound handle.
[HarmonyPatch]
static class HeadlessEvents
{
    static IEnumerable<MethodBase> TargetMethods()
    {
        yield return AccessTools.AsyncMoveNext(AccessTools.Method(typeof(DenseVegetation), "Rest"));
        yield return AccessTools.AsyncMoveNext(AccessTools.Method(typeof(JungleMazeAdventure), "SafetyInNumbers"));
        yield return AccessTools.AsyncMoveNext(AccessTools.Method(typeof(PunchOff), "Nab"));
        yield return AccessTools.AsyncMoveNext(AccessTools.Method(typeof(Amalgamator), "CombineDefends"));
        yield return AccessTools.AsyncMoveNext(AccessTools.Method(typeof(Amalgamator), "CombineStrikes"));
        // Trial's abandon confirmation closes both screens before killing the player.
        yield return AccessTools.AsyncMoveNext(AccessTools.Method(typeof(RunManager), "AbandonInternal"));
        yield return AccessTools.Method(typeof(Crusher), "BeforeDeath");
        yield return AccessTools.Method(typeof(Rocket), "BeforeDeath");
    }

    static IEnumerable<CodeInstruction> Transpiler(IEnumerable<CodeInstruction> instructions)
    {
        foreach (var instruction in instructions)
        {
            if (instruction.operand is MethodInfo method &&
                ((method.DeclaringType == typeof(NDebugAudioManager) && method.Name is "Play" or "Stop") ||
                 (method.DeclaringType == typeof(NAudioManager) && method.Name == "PlayOneShot") ||
                 (method.Name == "Close" && (method.DeclaringType == typeof(NCapstoneContainer) ||
                                             method.DeclaringType == typeof(NMapScreen))) ||
                 (method.DeclaringType == typeof(NGame) && method.Name is "ScreenShakeTrauma" or "ScreenRumble")))
            {
                yield return new CodeInstruction(OpCodes.Pop).MoveLabelsFrom(instruction);
                foreach (var arg in method.GetParameters()) yield return new CodeInstruction(OpCodes.Pop);
                if (method.ReturnType == typeof(int)) yield return new CodeInstruction(OpCodes.Ldc_I4_0);
            }
            else yield return instruction;
        }
    }
}
