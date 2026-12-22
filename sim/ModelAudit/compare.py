"""Compare the installed game and built Sts2Bench model databases, one at a time.

    taskset -c 0 python sim/ModelAudit/compare.py

Run scripts/setup_sim.sh first. Named effects beyond CardFaceBaseValues have
no common API. Export them alongside simulator fields for source review.
"""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "results/accuracy_runs/audit"


def dump(dotnet, side):
    dll = HERE / "bin/Release/net9.0/ModelAudit.dll"
    output = subprocess.check_output([dotnet, str(dll), side], cwd=ROOT / "third_party/sts2-cli")
    models = json.loads(output)
    (OUTPUT / f"{side}.json").write_bytes(output)
    return models


def compare(game, sim):
    differences = []
    extras = []

    def check(category, model, level, field, real, actual):
        if real != actual:
            differences.append(dict(category=category, model=model, level=level, field=field,
                                    game=real, sim=actual))

    for category in ("cards", "relics", "potions", "variants"):
        a, b = game[category], sim[category]
        print(category, "game", len(a), "sim", len(b), "common", len(a.keys() & b.keys()))
        for key in sorted(a.keys() | b.keys()):
            if key not in a or key not in b:
                check(category, key, "", "present", key in a, key in b)
                continue
            if category in ("relics", "potions"):
                for field in a[key].keys() | b[key].keys():
                    check(category, key, "", field, a[key].get(field), b[key].get(field))
                continue
            if category == "cards":
                check(category, key, "", "pools", a[key]["pools"], b[key]["pools"])
            for level in ("basic", "upgrade"):
                real, actual = a[key][level], b[key][level]
                if not real or not actual:
                    check(category, key, level, "exists", bool(real), bool(actual))
                    continue
                for field in sorted((real.keys() | actual.keys()) - {"fields", "values"}):
                    check(category, key, level, field, real.get(field), actual.get(field))
                for field, value in actual["values"].items():
                    # The simulation uses zero for an absent literal.
                    check(category, key, level, field, real["values"].get(field, 0), value)
                if category == "cards":
                    for field in sorted(real["values"].keys() - actual["values"].keys()):
                        extras.append([key, level, field, real["values"][field], json.dumps(actual["fields"])])

    (OUTPUT / "differences.json").write_text(json.dumps(differences, indent=2) + "\n")
    with (OUTPUT / "named-values.csv").open("w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(["card", "level", "game_variable", "game_value", "sim_numeric_fields"])
        rows.writerows(extras)
    print("Additional named variables for source review", len(extras), "across", len({x[0] for x in extras}), "cards")
    groups = defaultdict(list)
    for diff in differences:
        key = tuple(str(diff[field]) for field in ("category", "level", "field", "game", "sim"))
        groups[key].append(diff["model"])
    for key, names in groups.items():
        print(*key, len(names), *names)
    print("Differences by field", dict(Counter(d["field"] for d in differences)))


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dotnet = shutil.which("dotnet") or str(Path.home() / ".dotnet/dotnet")
    subprocess.run([dotnet, "build", str(HERE), "-c", "Release", "-m:1", "-v:q",
                    "-p:NuGetAudit=false", f"-p:RestoreSources={HERE}",
                    "-p:UseSharedCompilation=false", "--nologo"], check=True)
    compare(dump(dotnet, "game"), dump(dotnet, "sim"))
