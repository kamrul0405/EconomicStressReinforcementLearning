# Belief-state timing test (latent duration)

In the same controlled MDP, persistence rho is sampled once per episode
and is not directly observable. The current regime is visible. Because
P=rho I+(1-rho)11^T/3 is symmetric, the number S_t of same-regime
transitions over t observations is a sufficient statistic for the
likelihood over the three rho values. Prior uniform. Likelihood is
[p_stay(rho)]^S [(1-p_stay(rho))/2]^(t-S); p_stay=(1+2rho)/3.
Compute exact Bayes-adaptive DP on (t,S_t,capital assets,current regime),
where predictive transition matrix is posterior-weighted and the statistic
increments if the next regime is unchanged. The oracle knows the prior and
transition family but not actual context or future shocks. Compare known-
context optimum to Bayes optimum; difference is the value of knowing
persistence at t=0 under the prior, not necessarily the masked policy's
performance gap. Compare reactive masked learning to history-aware
Double Q learning observing only (t,S_t,assets,regime), not true rho or the
posterior probabilities. Same exploring-start reset and transition budget
as context-observed and reactive Double Q; sample S_t at synthetic reset
from Binomial(t,p_stay), conditional on true rho, with stationary uniform
current regime, reachable assets independent. This samples valid histories
without exposing rho to the actor; real evaluation always starts t=0,S=0.
Five matched seeds, 400 updates x 32768 active transitions, same algorithm
and action mask; no Bayes model or target values in learner. Exact
conditional-policy evaluation under each rho plus paired fresh paths,
reported across context and uniform prior. History may help or hurt due
larger tabular space; report all outcomes. No Bayesian oracle advantage
claim over policies with identical information if they use true context.
Illustrative MDP only.
