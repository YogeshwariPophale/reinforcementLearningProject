# Proposal-aligned primary results

## Experiment

The proposal comparison uses the fixed 9 x 9 maze, four cardinal actions, 100-step episodes, goal-conditioned coordinate observations, and the same 30 evaluation start/goal pairs for each method. The obstacle map is fixed; at every episode the start and goal are drawn uniformly at random, without replacement, from the 66 free cells (4,290 possible start/goal pairs). Each method was trained for 3,000 episodes with seeds 0, 1, and 2.

## Success on the fixed 30-pair evaluation set

| Method | Seed success rates | Mean and sample SD | Seeds meeting 80% |
|---|---|---|---|
| DQN | 80.0%, 73.3%, 53.3% | 68.9% and 13.9 percentage points | 1 of 3 |
| DQN + HER (k=4) | 86.7%, 90.0%, 86.7% | 87.8% and 1.9 percentage points | 3 of 3 |
| DQN + RND (scale 0.1) | 86.7%, 33.3%, 36.7% | 52.2% and 29.9 percentage points | 1 of 3 |

Caveat: the 30 evaluation pairs were drawn from the same pool as the training start/goal pairs, and 16 to 19 of the 30 also appeared in training for each seed. This set is therefore fixed and shared across methods, but not strictly held out. The next section removes that overlap.

## Success on start/goal pairs never seen in training

Each saved final checkpoint was re-evaluated (`python -m maze_rl heldout`) on every start/goal pair that did not occur in that seed's training episodes (2,115 to 2,155 of the 4,290 possible pairs per seed, 100-step limit, greedy policy).

| Method | Seed success rates | Mean and sample SD | Seeds meeting 80% |
|---|---|---|---|
| DQN | 68.6%, 63.7%, 49.7% | 60.7% and 9.8 percentage points | 0 of 3 |
| DQN + HER (k=4) | 80.6%, 81.2%, 79.9% | 80.6% and 0.7 percentage points | 2 of 3 |
| DQN + RND (scale 0.1) | 73.9%, 39.3%, 30.3% | 47.8% and 23.0 percentage points | 0 of 3 |

The ranking (HER, then DQN, then RND) is the same as on the 30-pair set, but every method scores lower on unseen pairs, so the 30-pair numbers are optimistic. Use this table for held-out claims.

## Success by start-to-goal shortest-path distance (unseen pairs, mean over seeds)

| Method | Short (1-5 steps) | Medium (6-10) | Long (11+) |
|---|---|---|---|
| DQN | 69.5% | 56.4% | 52.8% |
| DQN + HER | 86.8% | 76.7% | 77.8% |
| DQN + RND | 58.3% | 42.8% | 38.3% |

All three methods do worse as the shortest path gets longer; HER degrades least. The bucket sizes are roughly 780-800, 970-1000 and 340-370 pairs per seed.

## Training interactions to reach 80%

Training environment steps at the first evaluation (every 25 episodes, on the 30-pair set) whose success rate was at least 80%:

| Method | Seeds reaching 80% | Steps for each reaching seed | Mean of reaching seeds |
|---|---|---|---|
| DQN | 1 of 3 | 99,251 (seed 0) | 99,251 |
| DQN + HER | 3 of 3 | 43,210; 50,413; 39,468 | 44,364 |
| DQN + RND | 1 of 3 | 89,390 (seed 0) | 89,390 |

Resolution is one evaluation interval (25 episodes). The means cover only the seeds that reached 80%, so DQN and RND are single-seed values and are not directly comparable to HER's three-seed mean.

## Path length

Mean successful path lengths on the 30-pair set were 5.34 steps for DQN, 5.69 for HER, and 5.79 for RND. Path length is conditional on success.

## Scope note

Alternate layouts, wall-map observations, curricula, sensitivity sweeps, and the fully informed BFS planner are exploratory extensions (see `configs/exploratory.json`). They are not used for the primary comparison or claims. Three seeds and one maze do not establish a universal ranking.
