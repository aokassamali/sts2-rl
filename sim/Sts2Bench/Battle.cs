using System.Runtime.CompilerServices;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

sealed class Battle : ICardSelectionDecisionSource
{
    private sealed class Choice(CardSelectionRequest request)
    {
        public readonly CardSelectionRequest Request = request;
        public readonly List<CardModel> Picks = new();
        public readonly TaskCompletionSource<IReadOnlyList<CardModel>> Answer = new();
        public bool CanFinish => Picks.Count >= Request.MinCount || (Request.Cancelable && Picks.Count == 0);
    }

    private readonly RunState run;
    private readonly Player player;
    private readonly CombatRoom room;
    private readonly Catalog.Preview preview = new();
    private readonly SortedDictionary<Catalog.Face, int[]> piles = new();
    private readonly List<(CardModel? Card, Creature? Target)> moves = new();
    private TaskCompletionSource<Choice> pending = new();
    private Task action;
    private int decisions;

    // Clone the empty map before creating the player. CloneReseeded rewrites the seed text.
    [UnsafeAccessor(UnsafeAccessorKind.Constructor)]
    private static extern RunState Copy(RunState source, RunRngSet rng, bool imagination);

    public Battle(Encounter encounter, string seed, int hp, bool randomLoadout, int[]? deck)
    {
        run = Copy(encounter.Template, new RunRngSet(seed), false);
        player = CombatView.PreparePlayer(run, hp);
        room = encounter.CreateRoom(run, this);
        if (randomLoadout) RandomLoadout.Add(player, encounter.Id, null);
        if (deck != null)
        {
            foreach (var card in player.Deck.Cards.ToArray()) player.Deck.RemoveInternal(card);
            foreach (int id in deck)
            {
                var card = Catalog.NewCard(id);
                card.AssignOwner(player);
                card.FloorAddedToDeck = 1;
                player.Deck.AddInternal(card);
            }
        }
        run.PushRoom(room);
        action = room.Enter(run);
        WaitForDecision();
    }

    public Task<IReadOnlyList<CardModel>> ChooseCardsAsync(CardSelectionRequest request)
    {
        if (request.IsBundleSelection)
            throw new NotSupportedException($"Bundle choice from {request.Source?.Id}");
        if (request.MaxCount == 0) return Task.FromResult<IReadOnlyList<CardModel>>([]);
        var choice = new Choice(request);
        pending.SetResult(choice);
        return choice.Answer.Task;
    }

    private void WaitForDecision()
    {
        // Continuations can publish the next choice from a different thread.
        if (!action.IsCompleted)
            Task.WhenAny(action, pending.Task).GetAwaiter().GetResult();
        if (action.IsCompleted) action.GetAwaiter().GetResult();
    }

    private async Task Play(CardModel card, Creature? target)
    {
        if (await room.Engine.PlayCardWithResultAsync(player, card, target) is null)
            throw new InvalidOperationException($"Engine rejected {card.Id}");
        room.Engine.CheckWinCondition();
    }

    public int Step(int move, int cap)
    {
        if (Ended) return Resolve();
        var (card, target) = moves[move];
        decisions++;
        if (pending.Task.IsCompleted)
        {
            var choice = pending.Task.Result;
            if (card != null) choice.Picks.Add(card);
            if (card == null || choice.Picks.Count == choice.Request.MaxCount)
            {
                pending = new();
                choice.Answer.SetResult(choice.Picks);
                WaitForDecision();
            }
        }
        else
        {
            action = card == null ? room.Engine.EndPlayerTurnAsync() : Play(card, target);
            WaitForDecision();
        }

        if (Ended) return Resolve();
        return decisions >= cap ? 3 : 0;
    }

    private bool Ended => !pending.Task.IsCompleted && !room.Engine.IsInProgress;

    private int Resolve()
    {
        room.ResolveOutcomeAsync(generateRewards: false).GetAwaiter().GetResult();
        room.Exit(run).GetAwaiter().GetResult();
        run.PopCurrentRoom();
        return room.Engine.Won ? 1 : 2;
    }

    public void Result(Frame frame, int row, int outcome) =>
        frame.Result(row, outcome, player.Creature, room.Engine.State.RoundNumber, decisions);

    private void WritePiles(Frame frame, int row, PlayerCombatState combat)
    {
        piles.Clear();
        Count(combat.DrawPile, 0);
        Count(combat.DiscardPile, 1);
        Count(combat.ExhaustPile, 2);
        int col = 0;
        foreach (var (card, counts) in piles) frame.PileCard(row, col++, card, counts);

        void Count(CardPile pile, int index)
        {
            foreach (var card in pile.Cards)
            {
                var face = preview.Read(card);
                if (!piles.TryGetValue(face, out var counts)) piles[face] = counts = new int[3];
                counts[index]++;
            }
        }
    }

    public void Observe(Frame frame, int row)
    {
        var state = room.Engine.State;
        var combat = player.PlayerCombatState!;
        var hand = combat.Hand.Cards;
        preview.Clear();
        WritePiles(frame, row, combat);
        var choice = pending.Task.IsCompleted ? pending.Task.Result : null;
        frame.Player(row, player, run, state.RoundNumber);
        var enemies = CombatView.LivingEnemies(state).ToArray();
        for (int i = 0; i < enemies.Length; i++)
            frame.Enemy(row, i, enemies[i], player.Creature);

        moves.Clear();
        moves.Add(default);
        frame.MoveMask[row, 0] = choice?.CanFinish ?? true;
        IReadOnlyList<CardModel> cards = hand;
        if (choice != null)
        {
            frame.Choosing[row] = true;
            frame.Picks[row, 0] = choice.Request.MinCount;
            frame.Picks[row, 1] = choice.Request.MaxCount;
            if (choice.Request.Source is CardModel source) frame.Source[row] = Catalog.Card[source.Id];
            cards = hand.Concat(choice.Request.Candidates.Where(c => !hand.Contains(c))
                .OrderBy(preview.Read)).ToArray();
        }

        IReadOnlyList<Creature>? hittable = null;
        for (int i = 0; i < cards.Count; i++)
        {
            var card = cards[i];
            bool playable = i < hand.Count && card.CanPlay(out _);
            bool picked = choice?.Picks.Contains(card) ?? false;
            frame.Card(row, i, preview.Read(card), i < hand.Count, playable, picked);
            if (choice != null)
            {
                if (!picked && choice.Request.Candidates.Contains(card)) Add(null);
            }
            // Opening effects can win before the first decision. Only 0 collects that result.
            else if (playable && !Ended)
            {
                if (card.TargetType == TargetType.AnyEnemy)
                {
                    hittable ??= state.HittableEnemies;
                    for (int e = 0; e < enemies.Length; e++)
                        if (hittable.Contains(enemies[e])) Add(enemies[e], e);
                }
                else if (card.TargetType is TargetType.AnyPlayer or TargetType.AnyAlly)
                {
                    foreach (var target in CombatTargetCandidates.ForCard(state, player, card.TargetType))
                        Add(target);
                }
                else Add(null);
            }

            void Add(Creature? target, int enemy = -1)
            {
                frame.Move(row, moves.Count, i, enemy);
                moves.Add((card, target));
            }
        }
    }
}
