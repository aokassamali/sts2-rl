using System.Text.Json;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Runs;
using static CombatView;

sealed class Replay : ICardSelectionDecisionSource
{
    private record Recording(string Encounter, string Seed, int Hp, Move[] Moves);
    private record Move(string Action, Arguments? Args = null);
    private record Arguments(int CardIndex, int? TargetIndex = null);

    private readonly List<object> states = new();
    private int decision = 1;

    public static async Task Run(string path)
    {
        var json = new JsonSerializerOptions
        {
            PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
            RespectRequiredConstructorParameters = true,
        };
        foreach (string line in File.ReadLines(path))
        {
            var replay = new Replay();
            Recording? fight = null;
            object? result = null;
            string? error = null;
            try
            {
                fight = JsonSerializer.Deserialize<Recording>(line, json) ?? throw new JsonException("Empty fight");
                result = await replay.Play(fight);
            }
            catch (Exception ex)
            {
                error = $"{ex.GetType().Name}: {ex.Message}";
            }
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                encounter = fight?.Encounter, seed = fight?.Seed, states = replay.states, result,
                error, errorDecision = error == null ? (int?)null : replay.decision,
            }, json));
        }
    }

    private async Task<object?> Play(Recording fight)
    {
        var encounter = Encounter.Find(fight.Encounter).FirstOrDefault(e => e.Id == fight.Encounter)
            ?? throw new ArgumentException($"Unknown Act 1 encounter {fight.Encounter}");
        var run = new RunState(fight.Seed, encounter.Template.Acts[0], ascensionLevel: 0);
        var player = PreparePlayer(run, fight.Hp);
        var room = encounter.CreateRoom(run, this);
        run.PushRoom(room);
        try
        {
            await room.Enter(run);
            var engine = room.Engine;
            while (engine.IsInProgress)
            {
                states.Add(Snapshot(engine.State, player));
                // Include the first extra decision if combat outlasts the recording.
                if (decision > fight.Moves.Length) return null;
                await PlayMove(engine, player, fight.Moves[decision - 1]);
                decision++;
            }
            await room.ResolveOutcomeAsync(generateRewards: false); // Includes Burning Blood.
            return new { engine.Won, hp = player.Creature.CurrentHp, turns = engine.State.RoundNumber };
        }
        finally
        {
            await room.Exit(run);
            run.PopCurrentRoom();
        }
    }

    private static async Task PlayMove(CombatEngine engine, Player player, Move move)
    {
        if (move.Action == "end_turn")
        {
            await engine.EndPlayerTurnAsync();
            return;
        }
        if (move.Action != "play_card" || move.Args is not { } args)
            throw new ArgumentException($"Invalid move {move.Action}");

        var card = player.PlayerCombatState!.Hand.Cards[args.CardIndex];
        if (args.TargetIndex.HasValue != (card.TargetType == TargetType.AnyEnemy))
            throw new ArgumentException($"Wrong target for {card.Id} ({card.TargetType})");
        var target = args.TargetIndex is int index ? LivingEnemies(engine.State).ElementAt(index) : null;
        if (await engine.PlayCardWithResultAsync(player, card, target) is null)
            throw new InvalidOperationException($"Rejected {card.Id} at slot {args.CardIndex}");
        engine.CheckWinCondition();
    }

    private static object Snapshot(CombatState state, Player player)
    {
        var combat = player.PlayerCombatState!;
        var hero = player.Creature;
        return new
        {
            round = state.RoundNumber, combat.Energy, combat.MaxEnergy,
            hand = combat.Hand.Cards.Select(card => new
            {
                id = card.Id.ToString(), upgraded = card.IsUpgraded,
                cost = Cost(card),
                canPlay = card.CanPlay(out _), targetType = card.TargetType.ToString(),
            }).ToArray(),
            enemies = LivingEnemies(state).Select(enemy => new
            {
                id = enemy.Monster!.Id.ToString(), hp = enemy.CurrentHp, enemy.MaxHp, enemy.Block,
                intents = enemy.Monster.NextMove?.Intents
                    .Select(i => DescribeIntent(i, enemy, hero)).ToArray() ?? [],
                powers = enemy.Powers.Select(p => new { id = p.Id.ToString(), p.Amount }).ToArray(),
            }).ToArray(),
            player = new
            {
                hp = hero.CurrentHp, hero.MaxHp, hero.Block,
                powers = hero.Powers.Select(p => new { id = p.Id.Entry, p.Amount }).ToArray(),
            },
            drawPileCount = combat.DrawPile.Cards.Count, discardPileCount = combat.DiscardPile.Cards.Count,
        };
    }

    public Task<IReadOnlyList<CardModel>> ChooseCardsAsync(CardSelectionRequest request) =>
        throw new NotSupportedException($"Unexpected card_select from {request.Source?.Id}");
}
