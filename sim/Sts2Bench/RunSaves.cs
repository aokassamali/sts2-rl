using System.IO.Hashing;
using System.Text;
using Sts2Sim.Core.Runs;

// Wire order matches sts2rl.practice.KINDS.
enum SaveKind { Act1Boss = 1, Act2Start, Act2Boss, Act3Start, FinalBoss1, FinalBoss2 }

sealed record Position(RunState State, SaveKind Kind, int Bosses)
{
    public RunState Restart(string seed, bool exact)
    {
        if (exact) return State.CloneExact();
        if (!ulong.TryParse(seed, out ulong luck))
            luck = XxHash64.HashToUInt64(Encoding.UTF8.GetBytes(seed));
        return State.CloneReseeded(luck);
    }
}

sealed class RunSaves(Layout layout, int slots, int capacity)
{
    private readonly Dictionary<long, Position> positions = new();
    private readonly Queue<long>[] oldest = Enum.GetValues<SaveKind>().Select(_ => new Queue<long>()).ToArray();
    private readonly Position?[] reserved = new Position?[slots];
    private readonly Position?[] incoming = new Position?[slots];
    // Kind, new ID (zero for a skip), evicted ID, bosses already beaten.
    private readonly long[,] changes = layout.Add("saved", new long[slots, 4]);
    private long nextId;

    // The next game is requested while the current one can still be many moves from ending.
    public void Reserve(int row, long id) => reserved[row] ??= positions[id];

    public Position? Take(int row)
    {
        var position = reserved[row];
        reserved[row] = null;
        return position;
    }

    public void Save(int row, RunState run, SaveKind kind, int bosses)
    {
        changes[row, 0] = (long)kind;
        try
        {
            incoming[row] = new Position(run.CloneExact(), kind, bosses);
        }
        catch (RunCloneNotSupportedException) { }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Failed to save {kind}: {ex}");
        }
    }

    // Workers only read the pool. Publish their copies in slot order after the barrier.
    public void Publish()
    {
        for (int row = 0; row < slots; row++)
        {
            if (incoming[row] is not { } position) continue;
            incoming[row] = null;
            long id = ++nextId;
            positions.Add(id, position);
            var ids = oldest[(int)position.Kind - 1];
            ids.Enqueue(id);
            changes[row, 1] = id;
            if (ids.Count > capacity)
            {
                long evicted = ids.Dequeue();
                positions.Remove(evicted);
                changes[row, 2] = evicted;
            }
            changes[row, 3] = position.Bosses;
        }
    }
}
