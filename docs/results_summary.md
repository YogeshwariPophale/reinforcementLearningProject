# Results and interpretation

## Fixed maze

Three seeds, 3,000 episodes, and 30 held-out start/goal pairs per run:

| Method | Seed success rates | Mean (sample SD) | At 80% |
|---|---|---:|---:|
| DQN | 80%, 73.3%, 53.3% | 68.9% (13.9 pp) | 1/3 |
| HER k=4 | 86.7%, 90%, 86.7% | 87.8% (1.9 pp) | 3/3 |
| RND scale 0.1 | 86.7%, 33.3%, 36.7% | 52.2% (29.9 pp) | 1/3 |

## Held-out layouts

Five connected layouts with four extra interior walls, 20 pairs each. Mean success: DQN 46.0% (SD 4.4 pp), HER 61.7% (SD 2.5 pp), RND 33.7% (SD 16.1 pp). Learned agents show a layout-transfer gap.

## Fully informed reference

Breadth-first shortest-path planning achieved 100% success on all 100 held-out pairs. Mean steps by layout: 8.10, 6.35, 7.75, 7.70, 5.90. This is a planner with full map access, not a learned policy or a DQN/HER/RND result. It verifies the layouts are solvable.

## Transfer attempt and limitation

HER with wall-map observations and a gradual curriculum (up to four connected extra walls, 5,000 episodes, three seeds) averaged 48.9% on fixed-map pairs and about 37% on held-out layouts. It did not close the learned-policy gap. Do not claim learned agents solved layout generalization.

Run `python -m maze_rl planner --layouts 5 --episodes-per-layout 20` for the reference benchmark. Keep held-out layouts out of hyperparameter selection; future tuning needs separate validation layouts.
