# Matched-budget exploring-starts ablation

The first pre-specified study found limited PPO use of the wait action:
the iid full actor converged to the forced-spend value rather than the
adaptive DP, despite abundant transitions. The exploratory follow-up asks
whether training-state coverage, not simply larger compute, improves policy
learning. Preserve all original results. Exact same MDP, hyperparameters,
discount, PPO objective, optimizer, 400 updates, five matched seeds per
full/masked context, evaluation trajectories and action feasibility.
Alternative reset distribution: 1,344 of 2,688 trajectories begin with
empty assets at quarter zero; the other 1,344 begin at stratified quarters
1..15, adjusted to exactly 32,768 active transitions per update. Select
uniformly among portfolios reachable by that quarter (m+c<=t), current
regime and persistence uniformly. Past investment is sunk; the reward
counts only future cash and future spending. Actor and critic retain the
time index and capacity/budget. Padding before starting quarter is masked
out of PPO loss, GAE targets and transition count. Both training cohorts
receive the same 13.1072m active transitions per seed, not equal episode
count; this deliberately changes reset distribution, not compute budget.
No DP supervision, test-set tuning or initial-state cherry picking; final
update only. Compare exact deployed greedy and stochastic return, original
full-start policies, identical contextual controls and strongest standalone
project rule on the same independent paths. Report both positive and
negative outcomes. Compute expected visitation/conditional policy regret
under original zero-capacity initial distribution, all decisive persistence
switches and wait-vs-invest switches separately. Use crossed seed/path
bootstrap for matched comparisons. This is an exploratory follow-up
motivated by observed failure, not an independent confirmatory hypothesis.
