"""Evaluate the random Ironclad policy on the CLI's default A0 encounter."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
from statistics import mean
import time

from sts2rl.agents.random_agent import random_move
from sts2rl.combat import run_fight


def evaluate(agent, character, n_games=100, ascension=0):
    combats = []
    for seed in range(n_games):
        try:
            fight = run_fight(agent, character, seed, ascension)
        except Exception as exc:
            raise RuntimeError(f"Fight failed on seed {seed}: {exc}") from exc
        combats.append(fight)
        if len(combats) % 10 == 0:
            print(f"Completed {len(combats)}/{n_games} fights", flush=True)
    return combats


def summarize(combats, seconds):
    wins = sum(fight["won"] for fight in combats)
    decisions = sum(fight["decisions"] for fight in combats)
    avg_turns = mean(fight["turns"] for fight in combats)
    avg_hp_lost = mean(fight["hp_lost"] for fight in combats)
    print("\nAgent          Fights   Wins   Win rate   Avg net HP lost   Avg turns   Decisions/s")
    print(
        f"{combats[0]['agent']:<14} {len(combats):>6} {wins:>6} {wins / len(combats):>10.1%}"
        f" {avg_hp_lost:>17.2f} {avg_turns:>11.2f} {decisions / seconds:>13.1f}"
    )


def save_results(combats):
    directory = Path(__file__).resolve().parent / "results"
    directory.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = directory / f"fights_{timestamp}.csv"
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=combats[0].keys())
        writer.writeheader()
        writer.writerows(combats)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-games", type=int, default=100)
    args = parser.parse_args()
    if args.n_games < 1:
        parser.error("--n-games must be positive")

    print(f"Running {args.n_games} Ironclad A0 fights...", flush=True)
    start = time.perf_counter()
    combats = evaluate(random_move, "Ironclad", args.n_games)
    summarize(combats, time.perf_counter() - start)
    print(f"Saved {save_results(combats)}")


if __name__ == "__main__":
    main()
