# sts2-rl

This agent plays Slay the Spire 2 as the Ironclad on Ascension 10, through all three acts.
It learns with Proximal Policy Optimization (PPO). It starts from random weights and does not use search.

Article: [Can models learn game heuristics without being told about them?](https://asadkassamali.com/writing/can-models-learn-game-heuristics-without-being-told-about-them/)

## Result

The agent wins **27.3%** of 1,000 test games (273 games).

- The test games use the seeds `test-0` to `test-999`. Training does not use these seeds.
- In each test game, the agent plays the move with the highest score.
- The test date is December 25, 2026.

| Stage | Result |
| --- | --- |
| Games won | **27.3%** (273 of 1,000) |
| Act 1 completed | 88.9% |
| Act 2 completed | 78.3% |
| Final bosses reached | 76.0% |
| First final boss defeated, of the games that reached it | 80% |
| Second final boss defeated, of the games that reached it | 45% |

| Where the game ended | Act 1 | Act 2 | Act 3, before the bosses | First final boss | Second final boss | Won |
| --- | --- | --- | --- | --- | --- | --- |
| Games | 111 | 106 | 23 | 153 | 334 | 273 |

## Method

| Item | Value |
| --- | --- |
| Algorithm | PPO. Clip range 0.2. Generalized advantage estimation with lambda 0.95 and no discount. |
| Loss | Policy loss + 0.5 × value loss − 0.01 × entropy |
| Optimizer | Adam. Learning rate 0.0001. 2 passes for each update. 4,096 decisions in each step. |
| Network | Transformer. 4 layers, 128 wide, 4 attention heads. 1.06 million parameters. |
| Heads | One policy head and one value head for fights. One policy head and one value head for all other choices. |
| Reward | 0.02 for each floor. 0.2, 1, 2 and 5 for the four bosses. If a boss kills the agent, the agent gets a part of the reward for that boss. The part is 80% of the reward, multiplied by the fraction of the boss's health that the agent removed. |
| Practice | Half of the training games start from a saved position. The saved positions are the last choice before each boss, and the start of Act 2 and Act 3. |
| Test weights | A moving average of the training weights. |
| Training | 600 million decisions. Approximately 31 hours on one rented GPU. |
| Simulator | [sts2-sim](https://github.com/iRyougi/sts2-sim) |

## Run

You must have Python with PyTorch, and the .NET 9 SDK.

1. Build the simulator.

   ```bash
   bash scripts/setup_sim.sh
   ```

2. Do the tests.

   ```bash
   python -m unittest discover -s tests
   ```

3. Train a network.

   ```bash
   python train_many.py results/my-run --width 128 --layers 4 --heads 4 --hours 12 --device cuda
   ```

4. Record 1,000 test games.

   ```bash
   python record_games.py results/my-run/checkpoint.pt games.jsonl.gz --first 1000 --device cuda
   ```

5. Make the statistics page.

   ```bash
   python summarise_games.py games.jsonl.gz --out summary
   ```

6. Make a replay page for one game.

   ```bash
   python make_replay.py games.jsonl.gz --seed test-529 --out replay.html
   ```
