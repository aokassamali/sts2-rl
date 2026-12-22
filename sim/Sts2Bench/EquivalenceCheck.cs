using Sts2Sim.Core.Combat.StateDescription;

readonly record struct Outcome(bool Won = false, int Hp = 0, int Turns = 0, int Decisions = 0,
    CombatStateDescriptionDigest Hash = default, string? Error = null);

sealed class EquivalenceCheck(int count, long seed)
{
    private readonly Outcome[] first = new Outcome[count];
    private readonly Outcome[] replay = new Outcome[count];
    private CombatStateDescriptionBuilder combined = new();
    private long matches;

    public void Record(int index, Fight fight) => first[index] = fight.Result;
    public void Replay(int index, Fight fight) => replay[index] = fight.Result;

    public void FinishEncounter(string id)
    {
        var digest = new CombatStateDescriptionBuilder();
        digest.Append(id);
        int matched = 0, errors = 0;
        // Hash in seed order regardless of worker scheduling or replay order.
        for (int i = 0; i < count; i++)
        {
            digest.Append(unchecked((ulong)(seed + i)));
            Append(first[i]);
            Append(replay[i]);
            if (first[i] == replay[i])
                matched++;
            else
                Console.Error.WriteLine($"Mismatch encounter={id} seed={seed + i} first={first[i]} replay={replay[i]}");
        }
        matches += matched;
        var hash = digest.Build();
        combined.Append(hash.First);
        combined.Append(hash.Second);
        Console.WriteLine($"encounter={id} matched={matched}/{count} errors={errors} digest={Hex(hash)}");

        void Append(Outcome result)
        {
            if (result.Error != null) errors++;
            digest.Append(result.Error);
            digest.Append(result.Won);
            digest.Append(result.Hp);
            digest.Append(result.Turns);
            digest.Append(result.Decisions);
            digest.Append(result.Hash.First);
            digest.Append(result.Hash.Second);
        }
    }

    public bool PrintResult(int encounters, Options options, int errors)
    {
        long total = (long)encounters * count;
        bool passed = matches == total && errors == 0;
        Console.WriteLine($"check={(passed ? "PASS" : "FAIL")} encounters={encounters} " +
            $"loadout={(options.RandomLoadout ? "random" : "starter")} threads={options.Threads} seed={seed} " +
            $"matched={matches}/{total} passes=2 errors={errors} combined_digest={Hex(combined.Build())}");
        return passed;
    }

    private static string Hex(CombatStateDescriptionDigest hash) => $"{hash.First:x16}{hash.Second:x16}";
}
