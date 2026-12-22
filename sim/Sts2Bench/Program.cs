using System.Diagnostics;
using System.Globalization;
using Sts2Sim.Core.Content;
using Sts2Sim.Core.Models;

CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
if (args is ["--serve", ..])
    return FightServer.Run(args[1..]);

if (args is ["--replay", var path])
{
    ModelDb.Init(ContentRegistry.AllTypes);
    try
    {
        Replay.Run(path).GetAwaiter().GetResult();
        return 0;
    }
    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
    {
        Console.Error.WriteLine(ex.Message);
        return 1;
    }
}

Options options;
try
{
    options = Options.Parse(args);
}
catch (ArgumentException ex)
{
    Console.Error.WriteLine(ex.Message);
    Console.Error.WriteLine("Usage: Sts2Bench [--encounter ID|ALL] [--seed N] [--threads 1|2] " +
        "[--seconds S] [--warmup-seconds S] [--fights N] [--random-loadout] [--check]");
    Console.Error.WriteLine("       Sts2Bench --replay FILE");
    return 2;
}

// ModelDb holds canonical definitions. Initialize it once before starting any workers.
ModelDb.Init(ContentRegistry.AllTypes);
var encounters = Encounter.Find(options.Encounter).ToArray();
if (encounters.Length == 0)
{
    Console.Error.WriteLine($"Unknown Act 1 encounter {options.Encounter}");
    return 2;
}

int errors = 0;
var coverage = options.Check && options.RandomLoadout ? new Coverage() : null;
if (options.Check)
{
    var check = new EquivalenceCheck(options.Fights, options.Seed);
    foreach (var encounter in encounters)
    {
        RunBatch(encounter, options.Fights, double.PositiveInfinity, check.Record);
        // Change the preceding fights on replay to expose leaks between fights.
        RunBatch(encounter, options.Fights, double.PositiveInfinity, check.Replay, reverse: true);
        check.FinishEncounter(encounter.Id);
    }
    bool passed = check.PrintResult(encounters.Length, options, errors);
    coverage?.Print();
    return passed ? 0 : 1;
}

var target = encounters.Single();
if (options.WarmupSeconds > 0)
    RunBatch(target, int.MaxValue, options.WarmupSeconds, (_, _) => { }, warmup: true);

long fights = 0, decisions = 0, wins = 0, hpLost = 0, turns = 0, setupTicks = 0, decisionTicks = 0;
int initialHp = target.Template.Players[0].Creature.CurrentHp;
var gate = new object();
double elapsed = RunBatch(target, options.Fights, options.Seconds, (_, fight) =>
{
    var result = fight.Result;
    if (result.Error != null) return;
    lock (gate)
    {
        fights++;
        decisions += result.Decisions;
        wins += result.Won ? 1 : 0;
        hpLost += initialHp - result.Hp;
        turns += result.Turns;
        setupTicks += fight.SetupTicks;
        decisionTicks += fight.DecisionTicks;
    }
});

double perFight = 1.0 / Math.Max(1, fights);
double usPerTick = 1_000_000.0 / Stopwatch.Frequency;
Console.WriteLine($"encounter={target.Id} threads={options.Threads} seed={options.Seed} " +
    $"fights={fights} decisions={decisions} seconds={elapsed:F3} " +
    $"decisions/s={decisions / elapsed:F1} fights/s={fights / elapsed:F1} win_rate={wins * perFight * 100:F2}% " +
    $"avg_net_hp_lost={hpLost * perFight:F2} avg_turns={turns * perFight:F2} " +
    $"avg_decisions_per_fight={decisions * perFight:F2} avg_setup_us={setupTicks * usPerTick * perFight:F2} " +
    $"avg_decision_us={decisionTicks * usPerTick / Math.Max(1, decisions):F2} errors={errors}");
return errors == 0 ? 0 : 1;

double RunBatch(Encounter encounter, int limit, double seconds, Action<int, Fight> record,
    bool warmup = false, bool reverse = false)
{
    long next = -1;
    var timer = Stopwatch.StartNew();
    void Worker()
    {
        while (timer.Elapsed.TotalSeconds < seconds)
        {
            long index = Interlocked.Increment(ref next);
            if (index >= limit) break;
            int i = (int)(reverse ? limit - 1 - index : index);
            long seed = warmup ? options.Seed - 1 - i : options.Seed + i;
            Fight fight;
            try
            {
                fight = Fight.Play(encounter, seed, options, coverage).GetAwaiter().GetResult();
            }
            catch (Exception ex)
            {
                Interlocked.Increment(ref errors);
                Console.Error.WriteLine($"encounter={encounter.Id} seed={seed} warmup={warmup} replay={reverse} {ex}");
                fight = new Fight(new Outcome(Error: ex.GetType().FullName), 0, 0);
            }
            record(i, fight);
        }
    }

    Thread? second = options.Threads == 2 ? new Thread(Worker) : null;
    second?.Start();
    Worker();
    second?.Join();
    return timer.Elapsed.TotalSeconds;
}

record Options(string Encounter, int Threads, long Seed, double Seconds, double WarmupSeconds,
    int Fights, bool Check, bool RandomLoadout)
{
    public static Options Parse(string[] args)
    {
        string encounter = "SHRINKER_BEETLE_WEAK";
        int threads = 1;
        long seed = 0;
        int? fights = null;
        double? seconds = null;
        double warmup = 15;
        bool check = false, random = false;
        for (int i = 0; i < args.Length; i++)
        {
            string flag = args[i];
            if (flag == "--check") { check = true; continue; }
            if (flag == "--random-loadout") { random = true; continue; }
            if (++i == args.Length)
                throw new ArgumentException($"Missing value for {flag}");
            string value = args[i];
            switch (flag)
            {
                case "--encounter":
                    encounter = value;
                    break;
                case "--threads" when int.TryParse(value, out int n) && n is 1 or 2:
                    threads = n;
                    break;
                case "--seed" when long.TryParse(value, out seed):
                    break;
                case "--seconds" when double.TryParse(value, out double s) && double.IsFinite(s) && s > 0:
                    seconds = s;
                    break;
                case "--warmup-seconds" when double.TryParse(value, out warmup) && double.IsFinite(warmup) && warmup >= 0:
                    break;
                case "--fights" when int.TryParse(value, out int f) && f > 0:
                    fights = f;
                    break;
                default:
                    throw new ArgumentException($"Invalid option or value {flag} {value}");
            }
        }
        if (check && seconds.HasValue)
            throw new ArgumentException("--check takes --fights instead of --seconds");
        if (!check && encounter == "ALL")
            throw new ArgumentException("--encounter ALL requires --check");
        return new Options(encounter, threads, seed, seconds ?? (fights.HasValue ? double.PositiveInfinity : 10),
            warmup, fights ?? (check ? 200 : int.MaxValue), check, random);
    }
}
