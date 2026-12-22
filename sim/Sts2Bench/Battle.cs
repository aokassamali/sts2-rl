using System.Runtime.CompilerServices;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

// The simulator can publish its next choice from a continuation on another thread.
sealed class Pending<T> where T : class
{
    private TaskCompletionSource<T> next = new();
    public T? Current => next.Task.IsCompleted ? next.Task.Result : null;
    public void Publish(T choice) => next.SetResult(choice);

    public T Take()
    {
        var choice = next.Task.Result;
        next = new();
        return choice;
    }

    public void Wait(Task action)
    {
        if (!action.IsCompleted && !next.Task.IsCompleted)
            Task.WhenAny(action, next.Task).GetAwaiter().GetResult();
        if (action.IsCompleted) action.GetAwaiter().GetResult();
    }
}

sealed class Battle : IGame, ICardSelectionDecisionSource
{
    private readonly RunState run;
    private readonly Player player;
    private readonly CombatRoom room;
    private readonly CombatView view = new();
    private readonly Pending<CardPick> pending = new();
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
        pending.Wait(action);
    }

    public Task<IReadOnlyList<CardModel>> ChooseCardsAsync(CardSelectionRequest request)
    {
        if (request.IsBundleSelection)
            throw new NotSupportedException($"Bundle choice from {request.Source?.Id}");
        if (request.MaxCount == 0) return Task.FromResult<IReadOnlyList<CardModel>>([]);
        var choice = new CardPick(request);
        pending.Publish(choice);
        return choice.Answer.Task;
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
        var (card, target, _) = view.Moves[move];
        decisions++;
        if (pending.Current is { } choice)
        {
            if (choice.Select(card))
            {
                pending.Take().Answer.SetResult(choice.Picks);
                pending.Wait(action);
            }
        }
        else
        {
            action = card == null ? room.Engine.EndPlayerTurnAsync() : Play(card, target);
            pending.Wait(action);
        }

        if (Ended) return Resolve();
        return decisions >= cap ? 3 : 0;
    }

    private bool Ended => pending.Current == null && !room.Engine.IsInProgress;

    private int Resolve()
    {
        room.ResolveOutcomeAsync(generateRewards: false).GetAwaiter().GetResult();
        room.Exit(run).GetAwaiter().GetResult();
        run.PopCurrentRoom();
        return room.Engine.Won ? 1 : 2;
    }

    public void Result(Frame frame, int row, int outcome) =>
        frame.Result(row, outcome, player.Creature, room.Engine.State.RoundNumber, decisions);

    public void Observe(Frame frame, int row) =>
        view.Observe(frame, row, player, run, room.Engine.State, pending.Current, Ended);
}
