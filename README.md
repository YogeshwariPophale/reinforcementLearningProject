# Comparing Exploration Strategies for Deep Q-Learning in Maze Navigation

This repository compares DQN, DQN + HER, and DQN + RND in a sparse-reward goal-conditioned maze.

## Setup

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m maze_rl train --agent dqn --seeds 0 1 2
python -m maze_rl train --agent her --seeds 0 1 2
python -m maze_rl train --agent rnd --seeds 0 1 2
python -m maze_rl analyze --results-dir results
python run_planner_benchmark.py
python run_planner_benchmark.py
```

Reward is -1 per non-goal step and +10 at the goal. HER defaults to k=4 and RND bonus scale to 0.1. The CLI supports parameter ranges; see --help.

The fully informed breadth-first planner achieved 100% on 100 held-out pairs across five connected layouts. This is a reference planner, not a learned result. DQN/HER/RND still have a layout-transfer gap; see [the results summary](docs/results_summary.md).

Results are generated locally; the committed planner benchmark is at [results/planner_benchmark.json](results/planner_benchmark.json).
