# Proposal-aligned primary results

## Experiment

The proposal comparison uses the fixed 9 x 9 maze, four cardinal actions, 100-step episodes, goal-conditioned coordinate observations, and the same 30 held-out start/goal pairs for each method. The obstacle map is fixed; start and goal positions vary between episodes. Each method was trained for 3,000 episodes with seeds 0, 1, and 2.

## Held-out success

| Method | Seed success rates | Mean and sample SD | Seeds meeting 80% |
|---|---|---|---|
| DQN | 80.0%, 73.3%, 53.3% | 68.9% and 13.9 percentage points | 1 of 3 |
| DQN + HER (k=4) | 86.7%, 90.0%, 86.7% | 87.8% and 1.9 percentage points | 3 of 3 |
| DQN + RND (scale 0.1) | 86.7%, 33.3%, 36.7% | 52.2% and 29.9 percentage points | 1 of 3 |

HER had the highest mean success and least between-seed variation in these runs. The RND result varied substantially by seed. These findings describe this implementation and experiment; three seeds and one maze do not establish a universal ranking.

Mean successful path lengths were 5.34 steps for DQN, 5.69 for HER, and 5.79 for RND. Path length is conditional on success. The 80% interaction count is measured across a fixed evaluation batch and is not the exact first training step at which a rolling success rate crossed the threshold.

## Scope note

Alternate layouts, wall-map observations, curricula, sensitivity sweeps, and the fully informed BFS planner are exploratory extensions. They are not used for the primary comparison or claims in this report.
