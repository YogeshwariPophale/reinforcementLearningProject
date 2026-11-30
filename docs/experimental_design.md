# Experimental design

## Proposal scope

Compare standard DQN, DQN + HER, and DQN + RND in one fixed-obstacle, goal-conditioned maze. Train with multiple random seeds and evaluate on held-out start/goal configurations on the same maze. Report success rate, environment interactions to a chosen threshold, average successful path length, and learning curves.

## Primary implementation

The environment is a deterministic 9 x 9 grid with fixed obstacles, four cardinal actions, and a 100-step limit. Observation contains normalized agent and goal coordinates. Reward is +10 at the goal and -1 on other steps. Episodes end at goal or step limit. DQN is the baseline; HER and RND are separate extensions. Defaults: 3,000 episodes, 30 evaluation pairs, three seeds, HER k=4, RND scale=0.1, success threshold 80%.

## Scope boundary

Changing layouts, wall-map observations, layout curricula, and a fully informed BFS planner were exploratory additions. They changed the observation or task and are not part of the proposal's primary comparison. Keep any such results clearly separate or omit them from the primary report.

## Limitations

Only three seeds and one maze were used. The interaction-to-threshold statistic is computed on a fixed evaluation batch, not as an exact training timestep crossing. Do not make broad generalization claims from these runs.
