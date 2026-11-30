# Comparing Exploration Strategies for Deep Q-Learning in Maze Navigation

This project compares DQN, DQN + HER, and DQN + RND in the proposal's fixed-obstacle, goal-conditioned maze.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m maze_rl train --agent dqn --seeds 0 1 2
python -m maze_rl train --agent her --seeds 0 1 2
python -m maze_rl train --agent rnd --seeds 0 1 2
python -m maze_rl analyze --results-dir results
```

The proposal-aligned primary experiment uses held-out start/goal configurations on the same fixed maze, multiple seeds, matched training budgets, and reports success, threshold interactions, successful path length, and learning curves. Reward is -1 per non-goal step and +10 at the goal.

The editable IEEE-style report draft is [docs/IEEE_Project_Report.docx](docs/IEEE_Project_Report.docx). Alternate-layout training and the BFS planner are exploratory extensions, not part of the primary comparison.

Repository: https://github.com/YogeshwariPophale/reinforcementLearningProject
