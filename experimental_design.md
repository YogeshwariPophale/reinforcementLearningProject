# Experimental design

## Proposal scope

Compare standard DQN, DQN + HER, and DQN + RND in one fixed-obstacle, goal-conditioned maze. Train with multiple random seeds and evaluate on fixed start/goal configurations on the same maze. Report success rate, environment interactions to a chosen threshold, average successful path length, and learning curves.

## Primary implementation

The environment is a deterministic 9 x 9 grid with 15 fixed obstacles (66 free cells), four cardinal actions, and a 100-step limit. At every episode the start and goal are drawn uniformly at random, without replacement, from the 66 free cells (always different cells), giving 66 x 65 = 4,290 possible start/goal pairs. Observation contains normalized agent and goal coordinates. Reward is +10 at the goal and -1 on other steps. Episodes end at goal or step limit. DQN is the baseline; HER and RND are separate extensions. Defaults (`configs/default.json`): 3,000 episodes, 30 evaluation pairs, three seeds, HER k=4, RND scale=0.1, success threshold 80%.

## Evaluation

- **Fixed 30-pair set**: used during training every 25 episodes for learning curves and the threshold statistic. Its pairs come from the same pool as training pairs and partly overlap with them.
- **Unseen-pair evaluation**: after training, each final checkpoint is evaluated on every start/goal pair absent from that seed's training episodes (`python -m maze_rl heldout`). Results are also split by shortest-path distance.
- **Interactions to threshold**: training environment steps at the first evaluation at or above 80% success (resolution: 25 episodes). `python -m maze_rl analyze` computes it from `metrics.jsonl`.
- To train with the evaluation pairs excluded, add `--exclude-eval-pairs` (results then are not comparable with the saved runs).

## Scope boundary

Changing layouts, wall-map observations, layout curricula, and a fully informed BFS planner were exploratory additions. They changed the observation or task and are not part of the proposal's primary comparison. Their settings live in `configs/exploratory.json`. Keep any such results clearly separate or omit them from the primary report.

## Limitations

Only three seeds and one maze were used. The 80% threshold is crossed at evaluation granularity, not at an exact training step. RND used a single untuned bonus scale (0.1), and its bonus is computed when a transition is collected and stored in replay, not recomputed at sampling time; the report treats these as possible reasons for its variability, not as tested explanations. Do not make broad generalization claims from these runs.
