# Comparing Exploration Strategies for Deep Q-Learning in Maze Navigation

This repository implements the project proposal's comparison of **DQN**, **DQN + Hindsight Experience Replay (HER)**, and **DQN + Random Network Distillation (RND)** in a sparse-reward, goal-conditioned grid maze.

## Project status

The initial implementation scaffold and experiment defaults are in place. Results are not included yet; run the experiments after installing the dependencies. See [docs/experimental_design.md](docs/experimental_design.md) for defaults and unresolved design choices.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m maze_rl train --agent dqn --seeds 0 1 2
python -m maze_rl train --agent her --seeds 0 1 2
python -m maze_rl train --agent rnd --seeds 0 1 2
python -m maze_rl analyze --results-dir results
python -m maze_rl planner --layouts 5 --episodes-per-layout 20
```

Runs write per-episode metrics, configuration snapshots, and checkpoints under `results/`. Plotting and aggregation are available with `python -m maze_rl analyze --results-dir results`.

## Methods

- **DQN:** goal-conditioned neural Q-function, replay buffer, and target network.
- **HER:** the same DQN, with future achieved positions relabeled as goals and sparse rewards recomputed at replay time.
- **RND:** the same DQN with a fixed random target network and a trained predictor; running-variance-normalized prediction error supplies an intrinsic bonus during training.

All agents use the same maze, state/action representation, network backbone, and environment-step budget. The reward is **−1 per non-goal step and +10 on reaching the goal**. Evaluation reports held-out start/goal pairs and separate connected held-out layouts. Layout-transfer training includes the wall map in the observation and can gradually introduce extra walls through a curriculum.

The breadth-first planner is a fully informed navigation reference. It solved all 100 held-out test pairs in the recorded benchmark. It is not a learned agent and does not mean DQN, HER, or RND solved layout generalization. See [docs/results_summary.md](docs/results_summary.md) for results and limitations.

Experiment settings can be overridden per run. `--success-threshold` accepts 0–1 (default 0.8), `--her-k` accepts 0–16 (default 4 future goals per transition), and `--rnd-scale` accepts 0–2 (default 0.1). Reward overrides accept `--goal-reward` 1–20 (default 10) and `--step-penalty` −10–0 (default −1). Example: `python -m maze_rl train --agent her --her-k 6 --success-threshold 0.85 --seeds 0 1 2`.

## Repository layout

```text
maze_rl/       environment, networks, replay, agents, experiment CLI
configs/       versioned default experiment configuration
docs/          experimental design and result reporting notes
results/       generated runs (ignored by Git)
```

## Reproducibility

Each run records its seed and full resolved configuration. Use the same seed list and budgets for each method. The default configuration is deliberately modest for an initial smoke run; final course experiments should use the budgets and seed count agreed in the design notes.

## GitHub

To publish this local repository, create an empty GitHub repository, then run:

```bash
git remote add origin https://github.com/<OWNER>/<REPOSITORY>.git
git push -u origin main
```

This project is hosted at [YogeshwariPophale/reinforcementLearningProject](https://github.com/YogeshwariPophale/reinforcementLearningProject).
