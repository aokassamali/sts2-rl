"""Watch one fight, optionally replaying a seed from evaluate.py."""
import argparse

from sts2rl.agents.random_agent import random_move
from sts2rl.combat import run_fight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default="FIRSTTURN")
    args = parser.parse_args()
    result = run_fight(random_move, "Ironclad", args.seed, verbose=True)
    outcome = "Won" if result["won"] else "Lost"
    print(f"{outcome} in {result['turns']} turns | HP remaining: {result['ending_hp']}")


if __name__ == "__main__":
    main()
