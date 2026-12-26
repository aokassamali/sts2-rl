using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Content;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Merchant;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Events;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Cards;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Models.Events;
using Sts2Sim.Core.Models.Monsters;
using Sts2Sim.Core.Rewards;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

sealed class Run : IGame, IRunDecisionSource, ICombatCompletionValidator
{
    private sealed record Choice(ChoiceKind Kind, Action<Frame, int> Write)
    {
        public readonly TaskCompletionSource<int> Answer = new();
    }

    private readonly RunState run;
    private readonly Player player;
    private readonly CombatView view = new();
    private readonly RoomCounts rooms = new();
    private readonly Pending<Choice> pending = new();
    private readonly Task<int> driver;
    private readonly int acts;
    private readonly IReadOnlyDictionary<string, int> encounters;
    private readonly RunCoverage? coverage;
    private readonly RunRecording? recording;
    private readonly Dictionary<int, string>? path;
    private readonly bool saving;
    private SaveKind lastSave;
    private (int Act, int Id, int Second) boss;
    private bool atSecondBoss;
    private int bossesBeaten;
    private int bossStep;
    private int bossLost;
    private IReadOnlyList<Creature>? bossEnemies;
    private int Act => run.CurrentActIndex + 1;
    private int decisions;
    private (EventModel Event, int Key)? lastOption;

    public Run(string seed, int hp, int acts, int ascension, IReadOnlyDictionary<string, int> encounters,
        RunCoverage? coverage, bool saving, Position? start, bool exact, RunRecording? recording)
    {
        this.acts = acts;
        this.encounters = encounters;
        this.coverage = coverage;
        this.recording = recording;
        if (recording != null) path = new();
        this.saving = saving;
        if (start != null)
        {
            run = start.Restart(seed, exact);
            player = run.Players[0];
            bossesBeaten = start.Bosses;
            lastSave = start.Kind;
            atSecondBoss = start.Kind == SaveKind.FinalBoss2;
            bossStep = atSecondBoss ? 3 : bossesBeaten;
        }
        else
        {
            run = new RunState(seed, ActDefinition.GetRandomList(seed), ascensionLevel: ascension);
            player = Player.CreateForNewRun(ModelDb.Character<Ironclad>(), run);
            run.AddPlayer(player);
            if (hp > 0)
            {
                player.Creature.SetMaxHpInternal(hp);
                player.Creature.SetCurrentHpInternal(hp);
            }
        }
        driver = Play(start != null);
        pending.Wait(driver);
    }

    // RunDriver calls this before resolving rewards or entering the next act.
    private sealed class BossDefeated(CombatRoom room) : Exception
    {
        public readonly CombatRoom Room = room;
    }

    public void ValidateCompletedCombat(CombatState state)
    {
        recording?.CompleteCombat(run, player, state);
        if (run.CurrentRoom is CombatRoom { Encounter: { } encounter } combat)
            coverage?.Visit(Act, combat.RoomType.ToString(), encounter.IdEntry);
        if (run.CurrentRoom is CombatRoom { RoomType: RoomType.Boss } room)
        {
            bool firstOfTwo = run.Map.SecondBossMapPoint is { } second && run.CurrentMapPoint != second;
            int step = Act == 3 && !firstOfTwo ? 4 : Act;
            if (!room.Engine.Won)
            {
                // The driver pops this room before reporting game over. SpawnedEnemies
                // retains dead enemies and includes any that joined during the fight.
                bossLost = step;
                bossEnemies = state.SpawnedEnemies;
                return;
            }
            bossStep = step;
            if (firstOfTwo)
            {
                // RunDriver resolves victory effects and travel. Its next choice is still in this act.
                atSecondBoss = true;
                return;
            }
            // Credit the killing move even if the next screen is still a boss reward.
            bossesBeaten = Act;
            if (Act == acts) throw new BossDefeated(room);
        }
    }

    private async Task<int> Play(bool restart)
    {
        try
        {
            var runner = new RunDriver(run, this);
            if (coverage != null)
                runner.OnRoomResolved += (point, type) => coverage.Visit(Act, point.PointType.ToString(), type.ToString());
            if (path != null)
                runner.OnRoomResolved += (_, type) => path[run.TotalFloor] = type.ToString();
            var result = restart ? await runner.ContinueAsync() : await runner.RunAsync(int.MaxValue);
            if (run.IsGameOver) return 2;
            throw new InvalidOperationException($"Run ended before the boss died: {result.Outcome}");
        }
        catch (BossDefeated boss)
        {
            // The validator runs before combat cleanup and victory effects
            // (including Burning Blood). Stop after those, before boss rewards.
            await boss.Room.ResolveOutcomeAsync(generateRewards: false);
            return 1;
        }
    }

    private Task<int> Ask(ChoiceKind kind, Action<Frame, int> write)
    {
        var choice = new Choice(kind, write);
        pending.Publish(choice);
        return choice.Answer.Task;
    }

    public int Step(int move, int cap)
    {
        if (!driver.IsCompleted)
        {
            decisions++;
            pending.Take().Answer.SetResult(move);
            pending.Wait(driver);
            recording?.AfterCombat(player);
        }
        if (driver.IsCompleted) return driver.Result;
        if (acts > 1 && player.Creature.CombatState is { RoundNumber: > 150 }) return 3;
        return decisions >= cap ? 3 : 0;
    }

    public void Result(Frame frame, int row, int outcome)
    {
        if (outcome != 0) recording?.Finish(player, path!);
        frame.Result(row, outcome, player.Creature, run.TotalFloor, decisions, Act, bossesBeaten);
        frame.BossStep(row, bossStep);
        if (outcome != 2 || bossEnemies == null) return;
        int left = 0, full = 0;
        foreach (var enemy in bossEnemies)
        {
            var hp = BossHealth(enemy);
            left += hp.Left;
            full += hp.Full;
        }
        frame.BossLoss(row, bossLost, Math.Clamp(full - left, 0, full), full, bossEnemies);
    }

    private static (int Left, int Full) BossHealth(Creature enemy)
    {
        if (enemy.Monster is TestSubject subject)
        {
            // One creature, three successive bars. At 0 HP awaiting revival its
            // maximum still identifies the bar just emptied.
            int first = subject.FirstFormHp, second = subject.SecondFormHp, third = subject.ThirdFormHp;
            int future = enemy.MaxHp == first ? second + third : enemy.MaxHp == second ? third : 0;
            return (enemy.CurrentHp + future, first + second + third);
        }
        // After knockout the Giant sets both HP values to 999999999 until it explodes.
        if (enemy.Monster is WaterfallGiant giant && enemy.MaxHp > giant.MaxInitialHp)
            return (0, giant.MaxInitialHp);
        return (enemy.CurrentHp, enemy.MaxHp);
    }

    public void Observe(Frame frame, int row)
    {
        if (pending.Current is not { } choice)
        {
            frame.MoveMask[row, 0] = true;
            return;
        }
        var arrays = frame.Run!;
        if (boss.Act != Act)
            boss = (Act, encounters[run.CurrentActBossEncounter!.IdEntry],
                run.CurrentActSecondBossEncounter is { } second ? encounters[second.IdEntry] : 0);
        arrays.Write(row, choice.Kind, player, Act, atSecondBoss ? boss.Second : boss.Id, boss.Second,
            (run.CurrentRoom as EventRoom)?.Event);
        int col = 0;
        foreach (var point in MapTravel.GetTravelablePointsFrom(run, run.CurrentMapPoint!))
            arrays.Room(row, col++, point, rooms.After(point));
        choice.Write(frame, row);
        if (path != null && run.CurrentRoom is { } room && room.RoomType != RoomType.Map)
            path.TryAdd(run.TotalFloor, room.RoomType.ToString());
        recording?.Observe(run, player, choice.Kind);
        if (frame.Saves != null && run.CurrentRoom is not CombatRoom)
            SaveChoice(frame.Saves, row);
    }

    private SaveKind BeforeBoss => atSecondBoss ? SaveKind.FinalBoss2 : Act switch
    {
        1 => SaveKind.Act1Boss, 2 => SaveKind.Act2Boss, _ => SaveKind.FinalBoss1
    };

    private void SaveChoice(RunSaves saves, int row)
    {
        SaveKind kind;
        if (Act == 2 && lastSave < SaveKind.Act2Start) kind = SaveKind.Act2Start;
        else if (Act == 3 && lastSave < SaveKind.Act3Start) kind = SaveKind.Act3Start;
        else if (atSecondBoss || run.CurrentMapPoint!.Children.Contains(run.Map.BossMapPoint))
            kind = BeforeBoss;
        else return;
        if (kind <= lastSave) return;
        lastSave = kind;
        saves.Save(row, run, kind, bossesBeaten);
    }

    public async Task<CombatDecision> ChooseCombatActionAsync(CombatState state)
    {
        int move = await Ask(ChoiceKind.Fight, (f, r) => view.Observe(f, r, player, run, state, null));
        var (card, target, potion) = view.Moves[move];
        if (card != null) return new CombatDecision.PlayCard(card, target);
        if (potion != null) return new CombatDecision.UsePotion(potion, target);
        return new CombatDecision.EndTurn();
    }

    public async Task<IReadOnlyList<CardModel>> ChooseCardsAsync(CardSelectionRequest request)
    {
        var pick = new CardPick(request);
        while (pick.Picks.Count < request.MaxCount)
        {
            if (recording != null) recording.Source = request.Source?.Id.ToString();
            CardModel? selected;
            if (request.IsLiveCombatSelection)
            {
                var state = (CombatState)player.Creature.CombatState!;
                int move = await Ask(ChoiceKind.CardPick, (f, r) => view.Observe(f, r, player, run, state, pick));
                selected = view.Moves[move].Card;
            }
            else
            {
                var menu = new Menu<CardModel?>(ChoiceKind.CardPick);
                if (pick.CanFinish) menu.Skip(null);
                if (request.Bundles is { } bundles)
                {
                    for (int i = 0; i < bundles.Count; i++)
                    {
                        menu.Option(request.Candidates[i], OptionKind.CardBundle);
                        foreach (var card in bundles[i]) menu.Card(null, card, bundle: i + 1);
                    }
                }
                else
                {
                    // A second copy stays selectable until every copy has been picked.
                    foreach (var group in request.Candidates.GroupBy(CardKey))
                    {
                        var card = group.FirstOrDefault(c => !pick.Picks.Contains(c));
                        menu.Card(card, card ?? group.First(), picked: card == null);
                    }
                }
                selected = await Choose(menu, pick);
            }
            if (pick.Select(selected)) break;
        }
        return pick.Picks;
    }

    public async Task<MapPoint> ChooseMapPointAsync(IReadOnlyList<MapPoint> options)
    {
        recording?.EnterRoom(player);
        // There are no rewards between final bosses. Keep the map choice there and
        // when the last floor gave no choice before the first boss.
        bool showBoss = saving && options[0].PointType == MapPointType.Boss &&
            (lastSave < BeforeBoss || decisions == 0);
        if (options.Count == 1 && !showBoss)
            return options[0];
        int move = await Ask(ChoiceKind.Map, (frame, row) =>
        {
            Outside(frame, row);
            if (recording != null) recording.Columns = options.Select(p => p.coord.col).ToArray();
            for (int i = 0; i < options.Count; i++)
                frame.Move(row, i + 1, frame.Run!.FirstRoom + i);
        });
        return options[move - 1];
    }

    private void Outside(Frame frame, int row)
    {
        frame.Player(row, player, run, 0);
        view.WritePiles(frame, row, player, null);
    }

    private static (ModelId, int, string) CardKey(CardModel card) =>
        (card.Id, card.CurrentUpgradeLevel, string.Join(",", card.Enchantments
            .Select(e => $"{e.Id}:{e.Magnitude}").Order(StringComparer.Ordinal)));

    // Keep the original objects for the driver. Only the positions go on the wire.
    private sealed class Menu<T>(ChoiceKind kind)
    {
        public readonly ChoiceKind Kind = kind;
        public readonly List<T> Moves = [default!];
        public Dictionary<int, RunRecording.Button>? Buttons;
        public bool CanSkip { get; private set; }
        private readonly List<(CardModel Card, CardZone Zone, int Price, int Bundle, bool Picked, int Move)> cards = new();
        private readonly List<(OptionKind Kind, int Key, int Relic, int Potion, int Price,
            EventAmounts Amounts, int Move)> options = new();

        public void Skip(T move)
        {
            Moves[0] = move;
            CanSkip = true;
        }

        public void Card(T move, CardModel card, int price = 0, int bundle = 0, bool picked = false,
            CardZone zone = CardZone.Offer)
        {
            if (Kind == ChoiceKind.CardReward && cards.Any(c => CardKey(c.Card) == CardKey(card))) return;
            bool enabled = !picked && bundle == 0;
            cards.Add((card, zone, price, bundle, picked, enabled ? Moves.Count : 0));
            if (enabled) Moves.Add(move);
        }

        public void Option(T move, OptionKind kind, int key = 0, int relic = 0, int potion = 0,
            int price = 0, bool enabled = true, EventAmounts amounts = default, RunRecording.Button? button = null)
        {
            if (button != null) (Buttons ??= new())[options.Count] = button;
            options.Add((kind, key, relic, potion, price, amounts, enabled ? Moves.Count : 0));
            if (enabled) Moves.Add(move);
        }

        public int KeyOf(T selected)
        {
            int move = Moves.IndexOf(selected);
            return options.Single(o => o.Move == move).Key;
        }

        public void Write(Frame frame, int row, Catalog.Preview preview)
        {
            var arrays = frame.Run!;
            frame.MoveMask[row, 0] = CanSkip;
            for (int i = 0; i < cards.Count; i++)
            {
                var c = cards[i];
                frame.Card(row, i, c.Card, preview, c.Zone, false, c.Picked);
                arrays.CardPrices[row, i] = c.Price;
                arrays.Bundle[row, i] = c.Bundle;
                if (c.Move != 0) frame.Move(row, c.Move, i + 1);
            }
            for (int i = 0; i < options.Count; i++)
            {
                var o = options[i];
                arrays.Option(row, i, o.Kind, o.Key, o.Relic, o.Potion, o.Price, o.Amounts);
                if (o.Move != 0) frame.Move(row, o.Move, arrays.FirstOption + i);
            }
        }
    }

    private async Task<T> Choose<T>(Menu<T> menu, CardPick? pick = null)
    {
        int first = menu.CanSkip ? 0 : 1;
        int count = menu.Moves.Count - first;
        if (count == 0) throw new InvalidOperationException($"No legal moves for {menu.Kind}");
        if (count == 1) return menu.Moves[first];
        int move = await Ask(menu.Kind, (frame, row) =>
        {
            Outside(frame, row);
            if (recording != null) recording.Buttons = menu.Buttons;
            if (pick != null)
            {
                pick.Write(frame, row);
                // A single event option can open several prompts, including via a Neow relic.
                if (lastOption is { } last && run.CurrentRoom is EventRoom room && room.Event == last.Event)
                    frame.Run!.AskedKey[row] = last.Key;
                if (pick.Request.Source is RelicModel relic)
                    frame.Run!.AskedRelic[row] = Catalog.Runs.Relic[relic.Id];
            }
            menu.Write(frame, row, view.Preview);
        });
        return menu.Moves[move];
    }

    public Task<RewardDecision> ChooseRewardActionAsync(RewardsSet rewards)
    {
        recording?.AfterCombat(player);
        var next = RewardDecisionClassifier.Classify(rewards);
        if (next is RewardDecisionClassification.Automatic automatic) return Task.FromResult(automatic.Decision);
        var choices = ((RewardDecisionClassification.Choice)next).Candidates;
        var kind = choices[0] is RewardDecision.ResolveExtra { Reward: not CardReward }
            ? ChoiceKind.OtherReward : ChoiceKind.CardReward;
        var menu = new Menu<RewardDecision>(kind);
        foreach (var decision in choices)
        {
            switch (decision)
            {
                case RewardDecision.SkipCard or RewardDecision.ResolveExtra { Skip: true }
                    or RewardDecision.ResolveExtra { Reward: CardReward, SelectedCard: null }:
                    menu.Skip(decision);
                    break;
                case RewardDecision.TakeCard take:
                    menu.Card(decision, take.Card);
                    break;
                case RewardDecision.ResolveExtra { SelectedCard: { } card }:
                    menu.Card(decision, card);
                    break;
                case RewardDecision.SelectCardAlternative alt:
                    menu.Option(decision, OptionKind.RewardAlternative,
                        Catalog.Runs.OptionKey(null, alt.Alternative.OptionId),
                        button: recording == null ? null : new(alt.Alternative.OptionId));
                    break;
                case RewardDecision.ResolveExtra { Reward: PotionReward potion }:
                    menu.Option(decision, OptionKind.Potion, potion: Catalog.Runs.Potion[potion.Potion!.Id]);
                    break;
                case RewardDecision.ResolveExtra { Reward: CardRemovalReward }:
                    menu.Option(decision, OptionKind.CardRemoval);
                    break;
                default: throw new NotSupportedException($"Unknown reward {decision}");
            }
        }
        return Choose(menu);
    }

    public Task<ShopDecision> ChooseShopActionAsync(MerchantInventory inventory, Player player)
    {
        var menu = new Menu<ShopDecision>(ChoiceKind.Shop);
        menu.Skip(new ShopDecision.Leave());
        bool Available(MerchantEntry entry) => !entry.Purchased && entry.Price <= player.Gold;
        foreach (var entry in inventory.Cards.Where(Available).DistinctBy(e => (CardKey(e.Card), e.Price)))
            menu.Card(new ShopDecision.BuyCard(entry), entry.Card, entry.Price);
        foreach (var entry in inventory.Relics.Where(Available))
            menu.Option(new ShopDecision.BuyRelic(entry), OptionKind.Relic,
                relic: Catalog.Runs.Relic[entry.Relic.Id], price: entry.Price);
        if (player.PotionSlots.Contains(null))
            foreach (var entry in inventory.Potions.Where(Available))
                if (PotionCmd.CanProcure(entry.Potion, player))
                    menu.Option(new ShopDecision.BuyPotion(entry), OptionKind.Potion,
                        potion: Catalog.Runs.Potion[entry.Potion.Id], price: entry.Price);
        if (Available(inventory.CardRemoval))
            foreach (var card in player.Deck.Cards.Where(c => c.IsRemovable).DistinctBy(CardKey))
                menu.Card(new ShopDecision.BuyCardRemoval(card), card, inventory.CardRemoval.Price,
                    zone: CardZone.ShopRemoval);
        return Choose(menu);
    }

    public Task<RestSiteDecision> ChooseRestSiteActionAsync(Player player, IReadOnlyList<RestSiteDecision> candidates)
    {
        var menu = new Menu<RestSiteDecision>(ChoiceKind.Rest);
        var enabled = candidates.Where(c => c.IsEnabled);
        foreach (var choice in enabled.Where(c => c is not RestSiteDecision.Smith))
            menu.Option(choice, Enum.Parse<OptionKind>(choice.OptionId, ignoreCase: true));
        foreach (var smith in enabled.OfType<RestSiteDecision.Smith>().DistinctBy(c => CardKey(c.Card)))
            menu.Card(smith, smith.Card);
        return Choose(menu);
    }

    public Task<int?> ChooseTreasureRelicAsync(Player player, IReadOnlyList<RelicModel> relics)
    {
        var menu = new Menu<int?>(ChoiceKind.Treasure);
        menu.Skip(null);
        for (int i = 0; i < relics.Count; i++)
            menu.Option(i, OptionKind.Relic, relic: Catalog.Runs.Relic[relics[i].Id]);
        return Choose(menu);
    }

    public Task<CustomEventDecision> ChooseCustomEventActionAsync(EventModel model)
    {
        coverage?.Visit(Act, model.GetType().Name);
        return Task.FromResult(CustomEventDecisionPolicy.ChooseDefault(model));
    }

    // Each Ancient shows the relic's pickup text. The simulator only publishes its ID on the option.
    private EventAmounts AncientOffer(string id, Action<CardModel> show)
    {
        switch (id)
        {
            case "LOOMING_FRUIT": return new(MaxHp: 31);
            case "SIGNET_RING": return new(Gold: 888);
            case "SERE_TALON": return new(MaxHp: -9);
            case "GOLDEN_PEARL": return new(Gold: 150);
            case "CURSED_PEARL": show(ModelDb.Card<Greed>()); return new(Gold: 333);
            case "SILKEN_TRESS": return new(Gold: -player.Gold);
            case "NUTRITIOUS_OYSTER": return new(MaxHp: 11);
            case "PRECARIOUS_SHEARS": return new(Hp: -16);
            case "LARGE_CAPSULE":
            case "LEAFY_POULTICE":
                show(ModelDb.Card<StrikeIronclad>());
                show(ModelDb.Card<DefendIronclad>());
                return new(MaxHp: id == "LEAFY_POULTICE" ? -12 : 0);
            case "DOWSING_ROD": show(ModelDb.Card<Dowsing>()); break;
            case "HEFTY_TABLET": show(ModelDb.Card<Injury>()); break;
            case "NEOWS_SACRIFICE": show(ModelDb.Card<Guilty>()); break;
            case "NEOWS_TORMENT": show(ModelDb.Card<NeowsFury>()); break;
        }
        return default;
    }

    public async Task<EventOption> ChooseEventOptionAsync(IReadOnlyList<EventOption> options)
    {
        recording?.EnterRoom(player);
        var model = ((EventRoom)run.CurrentRoom!).Event;
        coverage?.Visit(Act, model is AncientEventModel ? "Ancient" : "Event", model.GetType().Name);
        var visible = model.GetVisibleState();
        var menu = new Menu<EventOption>(ChoiceKind.Event);
        for (int i = 0; i < options.Count; i++)
        {
            var option = options[i];
            void Show(CardModel card) => menu.Card(option, card, bundle: i + 1);
            var shown = visible.DescribeCandidate(option);
            string key = option.Key;
            int price = 0, relic = 0, potion = 0;
            EventAmounts amounts = default;
            if (option.OfferedContent is { } offer && model is AncientEventModel)
            {
                relic = Catalog.Runs.Relic[new ModelId("RELIC", offer.ContentId)];
                amounts = AncientOffer(offer.ContentId, Show);
            }
            foreach (var value in shown.Values)
            {
                if (value.Name == "GoldLossScope" && value.Value == "All") price = player.Gold;
                if (model is TheFutureOfPotions && value.Name == "TargetCardType") key += "_" + value.Value;
                if (value.Kind == VisibleValueKind.Integer)
                {
                    int n = int.Parse(value.Value);
                    // A payment already appears in option_prices. Only encode the other
                    // numbers on this button, never hidden rolls or future relic effects.
                    if (value.Name == "Gold" && model is EndlessConveyor or RanwidTheElder or LuminousChoir
                            or WhisperingHollow or WaterloggedScriptorium ||
                        value.Name.EndsWith("Cost", StringComparison.Ordinal) &&
                            model is TeaMaster or WelcomeToWongos or ZenWeaver or CrystalSphere)
                        price = n;
                    else amounts = value.Name switch
                    {
                        "Gold" or "SoloGold" or "JoinForcesGold" or "SmallChestGold" or "LargeChestGold"
                            or "GoldenFyshGold" or "Prize1" or "Prize2" or "Prize3" => amounts with { Gold = n },
                        "Heal" or "ClamRollHeal" => amounts with { Hp = n },
                        "HpLoss" when model is DrowningBeacon => amounts with { MaxHp = -n },
                        "HpLoss" or "RipHpLoss" or "Damage" or "SoloHp"
                            or "TakeTimeHpLoss" or "ExamineHpLoss" => amounts with { Hp = -n },
                        "MaxHp" or "CaviarMaxHp" or "MaxHpGain" => amounts with { MaxHp = n },
                        "MaxHpLoss" => amounts with { MaxHp = -n },
                        _ => amounts
                    };
                }
                if (value.Kind != VisibleValueKind.ContentId || model is RanwidTheElder or StoneOfAllTime)
                    continue;
                if (value.Name is "Card" or "CardId" or "Curse" or "CurseCardId" or "BirdCard" or "ToricCard"
                        or "Card1" or "Card2" or "ResistCurse" or "CurseTitle")
                    Show(model is SlipperyBridge bridge ? bridge.RandomCardToLose
                        : ModelDb.GetById<CardModel>(new ModelId("CARD", value.Value)));
                if (value.Name is "Relic" or "RelicId" or "RandomRelic" or "ReceiveRelic")
                    relic = Catalog.Runs.Relic[new ModelId("RELIC", value.Value)];
                if (value.Name is "Potion" or "PotionId")
                    potion = Catalog.Runs.Potion[new ModelId("POTION", value.Value)];
            }
            menu.Option(option, OptionKind.EventOption, Catalog.Runs.OptionKey(model.Id, key),
                relic, potion, price, option.IsEnabled, amounts,
                recording == null ? null : new(key, shown.Values.Where(v => v.Kind == VisibleValueKind.ContentId)
                    .ToDictionary(v => v.Name, v => v.Value)));
        }
        var selected = await Choose(menu);
        lastOption = (model, menu.KeyOf(selected));
        return selected;
    }
}
