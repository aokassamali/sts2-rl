"""Evaluate random play on one encounter or across full A0 runs."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
from statistics import mean
import time

from sts2rl.agents.random_agent import random_move
from sts2rl.agents.run_agent import random_run_move
from sts2rl.combat import run_fight
from sts2rl.run import run_game


def evaluate(agent, character, n_games=100, ascension=0, *, play=run_fight, first_seed=0,
             verbose=False):
    results = []
    for seed in range(first_seed, first_seed + n_games):
        try:
            result = play(agent, character, seed, ascension, verbose=verbose)
        except Exception as exc:
            raise RuntimeError(f"Evaluation failed on seed {seed}: {exc}") from exc
        results.append(result)
        if result.get("error"):
            print(f"Seed {seed} stopped at {result['last_decision']}: "
                  f"{result['error'].splitlines()[0][:160]}", flush=True)
        if len(results) % 10 == 0:
            print(f"Processed {len(results)}/{n_games} seeds", flush=True)
    return results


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


def summarize_runs(results, seconds):
    completed = [run for run in results if run["won"] is not None]
    print(f"\nCompleted {len(completed)}/{len(results)} runs | "
          f"Errors: {len(results) - len(completed)}")
    if not completed:
        return

    # The CLI's floor number restarts every act. Map choices count rooms across acts.
    act1 = sum(run["act"] >= 2 for run in completed)
    act2 = sum(run["act"] >= 3 for run in completed)
    wins = sum(run["won"] for run in completed)
    avg_rooms = mean(run["rooms_entered"] for run in completed)
    decisions = sum(run["decisions"] for run in results)
    print("Act 1 clears   Act 2 clears   Wins   Win rate   Avg rooms   Decisions/s")
    print(f"{act1:>12} {act2:>14} {wins:>6} {wins / len(completed):>10.1%}"
          f" {avg_rooms:>11.2f} {decisions / seconds:>13.1f}")
    best = max(completed, key=lambda run: (run["won"], run["act"], run["floor_in_act"]))
    print(f"Furthest seed {best['seed']} | Act {best['act']} floor {best['floor_in_act']}")


def save_results(results, prefix="fights"):
    directory = Path(__file__).resolve().parent / "results"
    directory.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = directory / f"{prefix}_{timestamp}.csv"
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-games", type=int, default=100)
    parser.add_argument("--full-run", action="store_true", help="Play from the opening to game over")
    parser.add_argument("--seed", type=int, default=0, help="First seed in the batch")
    parser.add_argument("--character", default="Ironclad")
    parser.add_argument("--verbose", action="store_true", help="Show individual decisions")
    args = parser.parse_args()
    if args.n_games < 1:
        parser.error("--n-games must be positive")

    if args.full_run:
        play, agent, report, prefix = run_game, random_run_move, summarize_runs, "runs"
    else:
        play, agent, report, prefix = run_fight, random_move, summarize, "fights"

    print(f"Running {args.n_games} {args.character} A0 {prefix}...", flush=True)
    start = time.perf_counter()
    results = evaluate(agent, args.character, args.n_games, play=play,
                       first_seed=args.seed, verbose=args.verbose)
    report(results, time.perf_counter() - start)
    print(f"Saved {save_results(results, prefix)}")
    if any(result.get("error") for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
