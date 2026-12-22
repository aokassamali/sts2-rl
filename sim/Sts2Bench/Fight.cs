using System.Diagnostics;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Combat.StateDescription;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Potions;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Random;

readonly record struct Fight(Outcome Result, long SetupTicks, long DecisionTicks)
{
    public static async Task<Fight> Play(Encounter encounter, long seed, Options options, Coverage? coverage)
    {
        long start = Stopwatch.GetTimestamp();
        var run = encounter.Template.CloneReseeded(unchecked((ulong)seed));
        var player = run.Players[0];
        // Policy and loadout draws never advance game RNG.
        var policy = new Policy(run.Rng.Seed, options.Check);
        var room = encounter.CreateRoom(run, policy);
        if (options.RandomLoadout)
            RandomLoadout.Add(player, encounter.Id, coverage);
        var automatic = coverage == null ? null : player.PotionSlots.OfType<PotionModel>()
            .Where(p => p.Usage == PotionUsage.Automatic).ToArray();

        run.PushRoom(room);
        await room.Enter(run);
        try
        {
            var engine = room.Engine;
            var state = engine.State;
            if (encounter.Id == "SLIMES_NORMAL" && state.SpawnedEnemies.Count != 4)
                throw new InvalidOperationException($"Unexpected slime count {state.SpawnedEnemies.Count}");

            int decisions = 0;
            long ready = Stopwatch.GetTimestamp();
            while (engine.IsInProgress)
            {
                var (index, target, potion) = policy.ChooseMove(state, player, options.RandomLoadout);
                decisions++;
                if (potion != null)
                {
                    await PotionCmd.Use(potion, player, target);
                    coverage?.Used(potion);
                    engine.CheckWinCondition();
                }
                else if (index == -1)
                {
                    await engine.EndPlayerTurnAsync();
                }
                else
                {
                    var card = player.PlayerCombatState!.Hand.Cards[index];
                    if (await engine.PlayCardWithResultAsync(player, card, target) is null)
                        throw new InvalidOperationException($"Engine rejected playable card at slot {index}");
                    coverage?.Used(card);
                    engine.CheckWinCondition();
                }
            }
            long end = Stopwatch.GetTimestamp();
            var hash = policy.Finish(state);
            if (automatic != null)
                foreach (var potion in automatic)
                    if (!player.PotionSlots.Contains(potion)) coverage!.Used(potion);

            // Resolve victory before reading HP so Burning Blood gets its normal heal.
            await room.ResolveOutcomeAsync(generateRewards: false);
            var result = new Outcome(engine.Won, player.Creature.CurrentHp, state.RoundNumber, decisions, hash);
            return new Fight(result, ready - start, end - ready);
        }
        finally
        {
            await room.Exit(run);
            run.PopCurrentRoom();
        }
    }
}

sealed class Policy(ulong seed, bool trace) : ICardSelectionDecisionSource
{
    public readonly record struct Move(int Index, Creature? Target, PotionModel? Potion = null);

    private readonly Rng random = new(seed, "sts2bench_policy");
    private readonly List<Move> moves = new();
    private CombatStateDescriptionBuilder hash = new();

    public Move ChooseMove(CombatState state, Player player, bool usePotions)
    {
        moves.Clear();
        moves.Add(new Move(-1, null)); // End Turn
        var hand = player.PlayerCombatState!.Hand.Cards;
        IReadOnlyList<Creature>? enemies = null;
        for (int i = 0; i < hand.Count; i++)
        {
            var card = hand[i];
            if (!card.CanPlay(out _)) continue;
            if (card.TargetType == TargetType.AnyEnemy)
            {
                foreach (var enemy in enemies ??= state.HittableEnemies)
                    moves.Add(new Move(i, enemy));
            }
            else if (card.TargetType is TargetType.AnyAlly or TargetType.AnyPlayer)
            {
                foreach (var target in CombatTargetCandidates.ForCard(state, player, card.TargetType))
                    moves.Add(new Move(i, target));
            }
            else
                moves.Add(new Move(i, null));
        }
        if (usePotions)
        {
            for (int i = 0; i < player.PotionSlots.Count; i++)
            {
                if (player.PotionSlots[i] is not { } potion) continue;
                if (potion.TargetType == TargetType.AnyEnemy)
                {
                    foreach (var enemy in enemies ??= state.HittableEnemies)
                        if (PotionCmd.CanUseManually(state, player, potion, enemy))
                            moves.Add(new Move(i, enemy, potion));
                }
                else
                {
                    var target = potion.TargetType is TargetType.AnyPlayer or TargetType.Self ? player.Creature : null;
                    if (PotionCmd.CanUseManually(state, player, potion, target))
                        moves.Add(new Move(i, target, potion));
                }
            }
        }

        var move = moves[random.NextInt(moves.Count)];
        if (trace)
        {
            CombatStateDescription.AppendExactState(ref hash, state);
            hash.Append(move.Potion != null);
            hash.Append(move.Index);
            hash.Append(move.Target?.CombatId);
        }
        return move;
    }

    public Task<IReadOnlyList<CardModel>> ChooseCardsAsync(CardSelectionRequest request)
    {
        // A cancelable request can also select zero when its minimum is positive.
        int cancel = request.Cancelable && request.MinCount > 0 ? 1 : 0;
        int count = random.NextInt(request.MinCount - cancel, request.MaxCount + 1);
        if (count < request.MinCount) count = 0;
        int[] order = Enumerable.Range(0, request.Candidates.Count).ToArray();
        random.Shuffle(order);
        if (trace)
        {
            hash.Append(request.Source?.Id.Entry);
            hash.Append(order.Length);
            foreach (var card in request.Candidates) hash.Append(card.Id);
            hash.Append(count);
            for (int i = 0; i < count; i++) hash.Append(order[i]);
        }
        return Task.FromResult<IReadOnlyList<CardModel>>(
            order.Take(count).Select(i => request.Candidates[i]).ToArray());
    }

    public CombatStateDescriptionDigest Finish(CombatState state)
    {
        if (trace) CombatStateDescription.AppendExactState(ref hash, state);
        return hash.Build();
    }
}
