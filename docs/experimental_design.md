# Experimental design and open decisions

## Proposal commitments

Compare standard DQN, DQN + HER, and DQN + RND in a fixed-obstacle, goal-conditioned maze with sparse success reward. Use multiple random seeds and held-out start/goal configurations. Report success rate, interactions needed to reach a chosen success threshold, average successful path length, and learning curves. HER and RND are separate extensions of the baseline.

## Initial implementation defaults

The proposal-aligned primary experiment uses one fixed 9 × 9 obstacle map, four cardinal moves, a 100-step cap, reward +10 at the goal and -1 per other step, and termination on success or timeout. The observation contains normalized agent and desired-goal coordinates. The primary test set uses held-out start/goal configurations on this same map. Alternate-map evaluation is an optional exploratory extension, not part of the proposal's primary claim.

The primary run defaults are in `configs/default.json`. The earlier longer runs compare three seeds under a 3,000-episode budget. Their results should remain labeled as project experiments rather than a statistically definitive claim.

## Decisions to settle before final runs

1. **Maze and held-out split:** evaluate unseen start/goal pairs on the fixed map plus five reproducibly generated connected layouts with four extra interior walls and 20 pairs per layout.
2. **Sparse reward convention:** +10 on goal, -1 per other step (current agreed default).
3. **Training budget and seeds:** specify final environment-step or episode budget and number of seeds. Three seeds are only a development default; 5–10 seeds gives a more informative variability estimate.
4. **Efficiency threshold:** 80% success rate (configurable for sensitivity analysis); report not reached if a run fails to meet it.
5. **HER settings:** future strategy with k=4 virtual goals per transition by default; configurable 0–16 for comparisons.
6. **RND reward scaling:** bonus scale 0.1 by default; configurable 0–2 for comparisons. Prediction error is normalized by its running variance.

## Metrics

- Success rate on the fixed evaluation set at each checkpoint and at final evaluation.
- Environment interactions to first reach the agreed success-rate threshold; mark as not reached if censored by the budget.
- Mean episode length among successful evaluation episodes; also report success rate so path length is not interpreted in isolation.
- Mean and dispersion across seeds, with per-seed learning curves.

Do not tune on held-out evaluation pairs or layouts. Keep a separate validation set if hyperparameters are tuned.
