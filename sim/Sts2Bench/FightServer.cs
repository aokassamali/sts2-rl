using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Sts2Sim.Core.Content;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Characters;

interface IGame
{
    int Step(int move, int cap);
    void Observe(Frame frame, int row);
    void Result(Frame frame, int row, int outcome);
}

static class FightServer
{
    // A command byte (0 reset, 1 step), then per slot four int32 values
    // (move, encounter index, HP, seed length), a padded UTF-8 seed, then
    // the deck size (-1 for the starter) and MaxDeck int32 card IDs.
    // With saves, append an int64 position ID. Index 1 restarts with new luck, 2 is exact.
    private const int SeedBytes = 128, MaxDeck = 64;
    private const int RequestBytes = 16 + SeedBytes + 4 * (1 + MaxDeck);

    public static int Run(string[] args)
    {
        using var output = Console.OpenStandardOutput();
        Console.SetOut(Console.Error);
        int slots = 64, threads = 1, cards = 0, cap = 0, acts = 1, saves = 0;
        int? ascension = null;
        bool random = false, runs = false, record = false;
        RunCoverage? coverage = null;
        for (int i = 0; i < args.Length; i++)
        {
            string flag = args[i];
            if (flag == "--coverage") { coverage = new RunCoverage(args[++i]); continue; }
            if (flag == "--runs") { runs = true; continue; }
            if (flag == "--record") { record = true; continue; }
            if (flag == "--random-loadout") { random = true; continue; }
            if (++i == args.Length || !int.TryParse(args[i], out int n))
                throw new ArgumentException($"Expected an integer for {flag}");
            if (flag == "--ascension")
            {
                if (n is < 0 or > 10) throw new ArgumentException("--ascension must be from 0 to 10");
                ascension = n;
                continue;
            }
            if (flag == "--saves" && n >= 0) { saves = n; continue; }
            if (n <= 0)
                throw new ArgumentException($"Expected a positive integer for {flag}");
            switch (flag)
            {
                case "--acts": acts = n; break;
                case "--slots": slots = n; break;
                case "--threads": threads = n; break;
                case "--max-cards": cards = n; break;
                case "--max-decisions": cap = n; break;
                default: throw new ArgumentException($"Unknown option {flag}");
            }
        }

        if (acts > 3 || (!runs && acts != 1))
            throw new ArgumentException("--acts requires --runs and a value from 1 to 3");
        if (!runs && ascension.HasValue)
            throw new ArgumentException("--ascension requires --runs");
        if (!runs && saves > 0) throw new ArgumentException("--saves requires --runs");
        if (!runs && record) throw new ArgumentException("--record requires --runs");
        int level = ascension ?? 0;
        bool full = acts > 1;
        if (cards == 0) cards = full ? 160 : runs ? 32 : 10;
        if (cap == 0) cap = full ? 3000 : runs ? int.MaxValue : 1000;
        ModelDb.Init(ContentRegistry.AllTypes);
        var encounters = Encounter.Find("ALL", withPlayer: false).OrderBy(e => e.Id, StringComparer.Ordinal).ToArray();
        var names = encounters.Select(e => e.Id).ToList();
        // Keep the 42 Act 1 rows, then append one sorted block per act.
        if (full) names.AddRange(Encounter.LaterActs().SelectMany(Encounter.Names));
        var ids = names.Select((name, i) => (name, i)).ToDictionary(e => e.name, e => e.i + 1);
        var layout = new Layout();
        var frame = new Frame(layout, slots, new FrameSizes(cards, full), runs, level, saves);
        var header = new Dictionary<string, object>
        {
            ["catalog"] = Catalog.Describe(), ["encounters"] = names,
            ["ironclad"] = ModelDb.Character<Ironclad>().CardPool.AllCards
                .Where(c => !c.IsMultiplayerOnly).Select(c => c.Id.ToString()),
            ["arrays"] = layout.Describe(), ["seed_bytes"] = SeedBytes, ["max_deck"] = MaxDeck,
        };
        if (runs) header["run"] = Catalog.Runs.Describe();
        output.Write(JsonSerializer.SerializeToUtf8Bytes(header));
        output.WriteByte((byte)'\n');

        using var input = Console.OpenStandardInput();
        int width = RequestBytes + (saves > 0 ? sizeof(long) : 0);
        var request = new byte[slots * width];
        var buffer = new byte[layout.Size];
        var games = new IGame?[slots];
        var records = record ? Enumerable.Range(0, slots).Select(_ => new RunRecording()).ToArray() : null;
        var startErrors = new Exception?[slots];
        int command = 0;
        using var barrier = new Barrier(threads);
        var workers = Enumerable.Range(1, threads - 1).Select(id => new Thread(() =>
        {
            while (true)
            {
                barrier.SignalAndWait();
                if (command < 0) return;
                Work(id);
                barrier.SignalAndWait();
            }
        })).ToArray();
        foreach (var worker in workers) worker.Start();
        try
        {
            while ((command = input.ReadByte()) >= 0)
            {
                input.ReadExactly(request);
                if (threads > 1) barrier.SignalAndWait();
                Work(0);
                if (threads > 1) barrier.SignalAndWait();
                frame.Saves?.Publish();
                layout.Write(output, buffer);
                if (records != null)
                {
                    output.Write(JsonSerializer.SerializeToUtf8Bytes(records, RunRecording.Format));
                    output.WriteByte((byte)'\n');
                    foreach (var item in records) item.Clear();
                }
            }
        }
        catch (EndOfStreamException) { }
        finally
        {
            command = -1;
            if (threads > 1) barrier.SignalAndWait();
            foreach (var worker in workers) worker.Join();
            coverage?.Save(acts);
        }
        return 0;

        void Work(int worker)
        {
            for (int row = worker; row < slots; row += threads)
            {
                var data = request.AsSpan(row * width, width);
                if (frame.Saves != null)
                {
                    long id = BinaryPrimitives.ReadInt64LittleEndian(data[RequestBytes..]);
                    if (id != 0) frame.Saves.Reserve(row, id);
                }
                var previous = command == 1 ? games[row] : null;
                var error = command == 1 ? startErrors[row] : null;
                int outcome = 0;
                if (previous != null && error == null)
                {
                    try
                    {
                        outcome = previous.Step(BinaryPrimitives.ReadInt32LittleEndian(data), cap);
                        if (outcome == 0) previous.Observe(frame, row);
                    }
                    catch (Exception ex)
                    {
                        layout.ClearRow(row);
                        error = ex;
                    }
                }
                if (command == 0 || outcome != 0 || error != null) Start(row, data);
                if (games[row] == null || startErrors[row] != null) frame.MoveMask[row, 0] = true;
                previous?.Result(frame, row, outcome);
                if (error != null) frame.Error(row, error);
            }
        }

        void Start(int row, ReadOnlySpan<byte> data)
        {
            games[row] = null;
            startErrors[row] = null;
            int index = BinaryPrimitives.ReadInt32LittleEndian(data[4..]);
            if (index == -1) return;
            try
            {
                int hp = BinaryPrimitives.ReadInt32LittleEndian(data[8..]);
                int length = BinaryPrimitives.ReadInt32LittleEndian(data[12..]);
                string seed = Encoding.UTF8.GetString(data.Slice(16, length));
                var deck = MemoryMarshal.Cast<byte, int>(data[(16 + SeedBytes)..]);
                IGame next = runs ? new Run(seed, hp, acts, level, ids, coverage,
                    frame.Saves != null, frame.Saves?.Take(row), index == 2, records?[row])
                    : new Battle(encounters[index], seed, hp, random,
                        deck[0] == -1 ? null : deck.Slice(1, deck[0]).ToArray());
                games[row] = next;
                next.Observe(frame, row);
            }
            catch (Exception ex)
            {
                // The preceding result still belongs to this frame. Collect the failed
                // opening with move 0 on the next step, just like a zero-decision win.
                layout.ClearRow(row);
                startErrors[row] = ex;
            }
        }
    }
}
