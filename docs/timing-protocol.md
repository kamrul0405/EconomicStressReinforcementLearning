# Mechanistic RL experiment: irreversible capital timing and regime persistence

Question: does a learned sequential policy exploit the option to wait and
the persistence of a favourable cash-contribution regime, beyond a rule
that invests whenever standalone discounted value is positive? This is a
new controlled finite-horizon experiment; it is not a reconstruction of
real NHS, RadNet or Australian margins. It is motivated by the real-options
literature (McDonald and Siegel, QJE 1986, doi:10.2307/1884175) and the
original capacity-allocation MDP.

State: quarter t (0..15), installed irreversible MRI and CT unit counts,
remaining budget (derived from counts and fixed prices), currently observed
regime r, and transition persistence rho. Budget 5 units; MRI costs 2, CT
1. Each quarter choose wait, one MRI or one CT subject to remaining budget.
Payment occurs at start; new capacity receives service at end of the
quarter after the next regime is realised. Existing capacity contributes
through remaining quarters. No terminal asset recovery, retained budget
is not credited as income. Cash contribution is per machine-equivalent
incremental activity above baseline, min(installed, headroom in next regime)
times assumed per-unit contribution. Discount at 8% effective annual.
Do not infer real unit margins from the NHS or RadNet counts.

Rho in {0, .5, .9}, with P=rho*I+(1-rho)*ones/3. All regimes have a
uniform stationary distribution and identical contemporaneous cash
economics across persistence contexts: only duration changes. Randomise
initial regime and persistence uniformly each training episode. Wait is
always feasible. Train tabular categorical clipped PPO and a matched
context-masked PPO (both actor and critic lack rho) using stochastic GPU
rollouts, GAE, Adam and entropy; five paired seeds, 400 updates x 2048
episodes x 16 steps per fit, four full-batch epochs. No DP value or policy
is used in training. Observe diagnostic learning at fixed checkpoints;
final update, no held-out selection. Primary deployed policy is greedy
masked argmax, secondary stochastic policy expected value. CPU and GPU
rollout parity tested; analytic gradient checked with finite differences.

Controls with the same purchase/defer choices, lag, horizon and information:
- Exact finite-horizon Bellman DP, true transition law (optimal conditional
  expected NPV; not future path foresight).
- Standalone-project NPV rule: compares invest now with no further purchases,
  accounting for future cashflows under the known transition law but
  ignores option to make later investments. Recompute each quarter.
- Hold-current-regime planner, same horizon and actions but assumes the
  observed regime persists. Stationary-mean planner assumes iid regimes.
- Do nothing. Separately, DP with wait forbidden while an affordable
  investment exists isolates the value of the option to defer. This
  conceptual restriction is NOT a fair RL-vs-planner comparator.
- Context-masked PPO is a reactive partial-observation ablation, not an
  optimal Bayesian or recurrent policy; context might be inferred from
  history by a different policy.

Use exact backward evaluation of each frozen policy under each true
transition matrix; report mean over initial regimes and five seeds, gap
to exact optimal, wait vs forced DP value, inferred first-order timing
and paired Monte Carlo contrasts (4096 new matched episodes per context,
uniform initial regimes; common uniforms across methods). Use crossed
seed/path uncertainty, no tuning on these samples. Report lower-tail NPV,
frequency of negative NPV, expected total investment cost, first purchase
time and probability of initial wait followed by a later order.
Evaluate identical state snapshots for rho=0 vs .9, accessible
m+c<=t; count decisive optimal action switches (both value margins >.01)
and fraction each learned policy recovers in both contexts. Report
all counterfactual pairs; additionally list initial/early state examples
and Q(wait)-best invest. No deliberate selection of favourable seeds.

Interpretation: a gain vs forced spend is option value, not learning;
a gain vs the same-action standalone rule is adaptive sequential planning
value, compared also with exact DP. Failure to close the DP gap or
advantage of simpler policies is informative. This finite model is a
mechanistic abstraction; no real forecasts, policy deployment or causal
claim. Separate from the timestamped financial underwriting exercise.
