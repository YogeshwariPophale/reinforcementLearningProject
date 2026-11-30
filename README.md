# DQN Exploration Methods for Fixed Maze Navigation

This project compares DQN, DQN with Hindsight Experience Replay (HER), and DQN with Random Network Distillation (RND) in the proposal's fixed-obstacle goal-conditioned maze.

## Setup

```bash
python -m pip install -r requirements.txt
python -m maze_rl train --agent dqn --seeds 0 1 2
python -m maze_rl train --agent her --seeds 0 1 2
python -m maze_rl train --agent rnd --seeds 0 1 2
python -m maze_rl analyze --results-dir results
```

The proposal-aligned runs use the same fixed 9 x 9 obstacle map, a shared 3,000-episode budget, three random seeds, and 30 held-out start/goal pairs. The reward is +10 at the goal and -1 on other steps.

- [Editable IEEE report](docs/IEEE_Project_Report.docx)
- [PDF preview](docs/IEEE_Project_Report_Preview.pdf)
- [Primary results and limitations](docs/results_summary.md)
- [Project proposal](docs/RL_Project_Proposal.pdf)
- Per-seed metrics and model checkpoints are in `results/{dqn,her,rnd}/seed_{0,1,2}/`.

Alternate-layout experiments and the BFS planner are exploratory extensions; they are not part of the primary claims.

Repository: https://github.com/YogeshwariPophale/reinforcementLearningProject
