# Experimental design

The project compares DQN, DQN + HER, and DQN + RND in a fixed-obstacle, goal-conditioned maze using sparse rewards. The task uses a 9x9 grid, four cardinal moves, and a 100-step cap. Reward is +10 at the goal and -1 for all other steps; reaching the goal or the step cap ends the episode. Observation concatenates normalized agent and goal coordinates.

Defaults: 300 episodes, 50 evaluation episodes, batch size 64, replay capacity 50,000, and a 128-unit MLP. Three seeds are a development starting point; use more for final variability estimates.

## Measures

- Evaluation success rate and mean successful path length.
- Interactions needed to reach the configurable success threshold (default 80%); report not reached if uncensored.
- Learning curves and variation across seeds.

HER uses future achieved goals, k=4 by default (configurable 0–16). RND uses running-variance-normalized prediction error, scale 0.1 by default (configurable 0–2). Keep held-out start/goal pairs out of tuning. The current environment provides the fixed layout; held-out layout generalization remains future work.
