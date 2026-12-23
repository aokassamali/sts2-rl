using Sts2Sim.Core.Map;
using Sts2Sim.Core.Rooms;

// check_runs: some rooms are automatic, and different encounters can start with the same enemies.
// Collect their names separately so they never become observations.
sealed class RunCoverage(string path)
{
    private readonly HashSet<(int, string)> seen = new();

    public void Visit(int act, params string[] names)
    {
        lock (seen)
            foreach (string name in names) seen.Add((act, name));
    }

    public void Save(int acts)
    {
        using var output = new StreamWriter(path);
        var later = Encounter.LaterActs();
        for (int i = 2; i <= acts; i++)
        {
            var act = later[i - 2];
            Report("rooms", Enum.GetNames<MapPointType>().Skip(1).Append("Event"));
            Report("normal", act.MonsterEncounterCandidates.Select(e => e.IdEntry));
            Report("elites", act.EliteEncounterCandidates.Select(e => e.IdEntry));
            Report("bosses", act.BossEncounterCandidates.Select(e => e.IdEntry));
            Report("events", act.EffectiveEventPool.Select(t => t.Name));
            Report("ancients", act.AncientPool.Concat(SharedAncientPool.All).Select(t => t.Name));

            void Report(string kind, IEnumerable<string> pool)
            {
                var names = pool.ToArray();
                var missing = names.Where(name => !seen.Contains((i, name))).ToArray();
                output.WriteLine($"act={i} {kind}={names.Length - missing.Length}/{names.Length}" +
                    (missing.Length == 0 ? "" : " missing=" + string.Join(",", missing)));
            }
        }
    }
}
