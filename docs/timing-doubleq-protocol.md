# Off-policy value-learning control: Double Q learning

Prior categorical PPO exhibits persistent premature spending; exposing
reachable continuation states improves but does not establish optimality.
A discrete action MDP permits a model-free value-learning benchmark
(H. van Hasselt, Double Q-learning, NeurIPS 2010). Compare tabular Double Q
against tabular PPO; not a DQN neural network. Two Q tables each learn
from the same observed rollouts with four synchronous batch TD sweeps,
randomly assigning transitions to one of the two estimators. Select the
next feasible greedy action using the updated table and evaluate it using
the other; terminal bootstrap zero. Group repeated state-action updates
by mean target rather than order-dependent online overwrites. Behaviour
uses epsilon-greedy over feasible actions on the sum of Q tables (epsilon
1 to .10 linearly, alpha .45 to .06). Initialise zero. No knowledge of
transition or optimal values is supplied to the learner.

Four cohorts (full context and masked persistence, zero-capacity resets
and exploring starts), five paired seeds each, 13.1072m active
transitions per fit, same original unshaped rewards, GPU rolls, exact
DP reference, context and horizon. Same evaluation path bank, greedy
deployment, no test tuning or stopping. Unlike on-policy actor training
this is a separate algorithm/behaviour exploration/TD target comparison;
do not isolate bootstrapping as causal. The tabular world is small enough
for a transparent optimum, so success means approximate recovery of exact
policy value and state-dependent investment timing, not universal
superiority or real-world value prediction. Report all four cohorts and
seeds, compare NPV, frontier, sensitivity to persistence and the learned
wait-vs-invest decisions with exact DP. Historical PPE/finance forecasts
remain separate. This exploratory study follows the observed PPO failure.
