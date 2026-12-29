# Mechanism: capital timing, information and model-free learning

**Controlled hypothesis.** Holding the instantaneous financial snapshot and
stationary regime frequencies fixed, only change duration rho. Equal economic
fundamentals can yield different capital decisions because the persistence of
the environment changes future opportunities. Same state (quarter 1, one CT,
low-headroom regime, remaining budget 4), exact wait-minus-best-invest Q is
-0.153 with iid regimes and +0.355 with rho=.9. Grid sign switch near .762.
The critical value is a property of this specified simulator, not a
universal healthcare parameter.

Six pre-specified exploration/follow-up study configurations total 60 fitted
policies and 786,432,000 GPU-simulated active transitions on RTX 5070;
each fit 13,107,200. Training uses sampled trajectories and CPU tabular
updates, not DP targets. Exact finite-horizon DP is the known-law reference
with same actions and no future realised shocks. The strongest standalone NPV
rule is nearly optimal; no generic model-free superiority claim.

| Known persistence rho | Exact DP | PPO initial | PPO exploring | PPO shaped | Double Q exploring |
|---|---:|---:|---:|---:|---:|
| 0.0 | 1.397 | 1.212 | 1.284 | 1.212 | 1.397 |
| 0.5 | 1.444 | 1.252 | 1.338 | 1.254 | 1.416 |
| 0.9 | 2.675 | 2.348 | 2.474 | 2.299 | 2.662 |

Greedy final policy values exact, averaged across five matched training
seeds. Double Q with exploring starts obtains 99.26% of the known-context DP
uniform-prior value (1.825 vs 1.839). High-persistence paired gain over
exploring PPO +0.175 (95% crossed bootstrap 0.145 to 0.201). PPO exploration
starts gain +0.119 (0.059 to 0.167) over initial PPO at rho=.9, despite same
active transitions. Shaping alone does not solve coverage: potential
telescopes exactly and policy optimum unchanged, but high-persistence
unshaped-to-shaped contrast -0.053 (-0.103 to -0.006). Differences between
algorithms include behaviour exploration and TD target; do not claim
bootstrapping alone caused the effect.

On all 104 decisive action-switch pairs including 78 wait/purchase
switches (same time, capital, regime; both Q margins >0.01), PPO original
recovers 24.0% overall and 13.8% wait-v-invest; exploring starts 55.0% and
51.5%; shaped 24.8%/14.6%; exploring Double Q 76.9%/76.9%. Reactive masked
policy cannot recover both choices in a matched snapshot by construction.

**Information.** Known-context exact optimum 1.8386 under uniform prior;
Bayesian model-aware history-only optimum 1.7180 (information difference
0.1206). Observed-history Double Q gains 0.2095 vs reactive masked
Double Q (1.6890 vs 1.4795) and recovers 98.31% of Bayes benchmark. No
posterior or DP targets were supplied to model-free learner. With four
consecutive regime stays, illustrative posterior assigns 78.3% to
rho=.9; after eight, 93.6%. This is conditional on known model family/prior.
Assuming the regime is iid when true rho=.9 reduces optional Double Q
expected NPV from 2.662 to 1.397, a 1.278 gap to the true DP optimum.
Even with identical stationary demand, wrong persistence assumptions
are economically material.

**Capital option decomposition.** At rho=.9 exact early-forced DP spends
5 units (NPV 2.0447), deadline-committed DP also spends 5 (NPV 2.2139),
and optional DP can walk away (NPV 2.6749; expected spend 3.5873).
0.1692 timing/mix premium = +0.0768 discounted cash contribution plus
0.0924 lower PV capex; 0.4610 additional abandonment value.
At rho=0 exact same-spend timing premium is zero; abandonment value 0.1851.
Paired high-persistence timing NPV contrast 0.1845 (0.1614 to 0.2068).
Deadline Double Q recovers only 0.0239 exact timing premium; paired
0.0409 (-0.0375 to 0.1088), not a reliable gain. That is the challenging
deadline case, no post hoc exclusion.
Discrete budget marginal value is context-specific: the fifth available
unit adds no NPV in iid regimes but 0.209 in persistent regimes; the
sixth adds 0.052 and eighth adds zero in persistent case. Not a universal
cost of capital or valuation of a real asset.

**Secondary operating evidence.** Under identical spend, highly persistent
deadline DP timing improves incremental headroom fulfilment +0.328 pp
(path interval 0.121 to 0.536), but optional abandonment reduces it by
11.321 pp (-11.689 to -10.953) while increasing NPV. Activity units are
machine-equivalent and hypothetical, not actual clinical success. Across
seven RadNet disclosed YoY quarters, selected four-modality count growth
correlates with consolidated revenue growth r=.966 and adjusted EBITDA
growth r=.861; selected MRI+CT share shift and EBITDA margin shift
r=.180 (Spearman -0.179). Scope differences, acquisitions, reimbursement,
weather and small sample preclude causal conclusions. Workload analysis
does not establish predicted profit/equity value. The first-vintage
forecast backcheck is separate from RL optimisation.

[Original timing protocol](timing-protocol.md) | [Exploration](timing-explore-protocol.md) |
[Shaping](timing-shaping-protocol.md) | [Double Q](timing-doubleq-protocol.md) |
[Bayes/history](timing-belief-protocol.md) | [Fixed commitment](timing-capital-protocol.md) |
[Healthcare secondary outcomes](timing-health-protocol.md).
