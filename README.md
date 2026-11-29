# Comparing Exploration Strategies for Deep Q-Learning in Maze Navigation

This repository compares DQN, DQN + Hindsight Experience Replay (HER), and DQN + Random Network Distillation (RND) in a sparse-reward, goal-conditioned grid maze.

## Quick start

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m maze_rl train --agent dqn --seeds 0 1 2
python -m maze_rl train --agent her --seeds 0 1 2
python -m maze_rl train --agent rnd --seeds 0 1 2
python -m maze_rl analyze --results-dir results
```

The task reward is **-1 per non-goal step and +10 at the goal**. DQN, HER, and RND share the same maze, network backbone, and training budget. HER adds future achieved-goal relabeling. RND adds normalized novelty prediction error during training.

Options: `--success-threshold` 0–1 (default 0.8), `--her-k` 0–16 (default 4), `--rnd-scale` 0–2 (default 0.1), `--goal-reward` 1–20 (default 10), and `--step-penalty` -10–0 (default -1).

See [docs/experimental_design.md](docs/experimental_design.md) for the proposal mapping and experiment defaults. Results are generated locally under `results/` and are not committed.

Repository hosted at https://github.com/YogeshwariPophale/reinforcementLearningProject.
