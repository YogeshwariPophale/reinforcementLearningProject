# DQN Exploration Methods for Fixed Maze Navigation

This project compares DQN, DQN with Hindsight Experience Replay (HER), and DQN with Random Network Distillation (RND) in the proposal's fixed-obstacle goal-conditioned maze.

## Setup

```bash
python -m pip install -r requirements.txt
python -m maze_rl train --agent dqn --seeds 0 1 2
python -m maze_rl train --agent her --seeds 0 1 2
python -m maze_rl train --agent rnd --seeds 0 1 2
python -m maze_rl analyze --results-dir results     # curves, final success, steps to 80%
python -m maze_rl heldout --results-dir results     # success on pairs never seen in training
python -m unittest discover tests                   # sanity tests
```

The proposal-aligned runs use the same fixed 9 x 9 obstacle map, a shared 3,000-episode budget, three random seeds, and 30 evaluation start/goal pairs. The reward is +10 at the goal and -1 on other steps. `configs/default.json` matches the configuration saved with each run in `results/`.

The 30 evaluation pairs partly overlap with training pairs, so held-out claims use `python -m maze_rl heldout` (see `results/unseen_pair_eval.json`). To retrain with the evaluation pairs excluded, add `--exclude-eval-pairs` to the train commands (use a different `--results-dir`).

- [Editable IEEE report](docs/IEEE_Project_Report.docx)
- [PDF preview](docs/IEEE_Project_Report_Preview.pdf)
- [Primary results and limitations](docs/results_summary.md)
- [Experimental design](docs/experimental_design.md)
- [Project proposal](docs/RL_Project_Proposal.pdf)
- Per-seed metrics and model checkpoints are in `results/{dqn,her,rnd}/seed_{0,1,2}/`; aggregated outputs are `results/summary.json`, `results/unseen_pair_eval.json` and `results/*_learning_curve.png`.

Alternate-layout experiments and the BFS planner (`maze_rl/planner.py`, `run_planner_benchmark.py`, `configs/exploratory.json`) are exploratory extensions; they are not part of the primary claims.

Repository: https://github.com/YogeshwariPophale/reinforcementLearningProject
