# Is a staffing audit valuable if the roster changes?

The original paired-report experiment assumed the hidden deployability fraction remained fixed over six years. This stress test changes only its persistence, not its initial cross-sectional distribution. The question is whether an audit of today's deployable staffing is still worth buying when staff availability later changes. It uses the already archived PPO policies and the calibration-based DP comparator; no policy is refitted or selected after seeing these scenarios. See staffing_path_plan.md for the prospective design.

## Four possible staffing processes

Keep all 36 test settings and all twelve occupancy/demand-persistence contexts per setting. Each starts at one of the same four equally weighted staffing fractions (0.025, 0.085, 0.13, 0.28); construction quote and emergency cost remain fixed. The initial binary staff audit is 80% accurate as before. Both occupancy values are disclosed for subsequent decisions; subsequent staffing is **never disclosed**. No actions are permitted to depend on future information.

* Permanent: fraction at every annual decision equals the initial one.
* Half retained: at each later decision retain the preceding year's fraction with probability 0.5, otherwise draw uniformly from all four original levels.
* Annual reset: at each later decision draw independently from that same distribution, independent of the initial audit.
* Opposite rank: low and high staffing levels swap ranks after the first year and then stay fixed (e.g. 0.025 becomes 0.28). A deliberately adverse boundary case.

All processes preserve each decision year's unconditional distribution of staffing levels. Demand and occupancy transitions are unaltered. A policy chooses its original branch from its allowable initial report labels and observed quote/persistence; it follows the same archived continuation in subsequent years. Actions do not observe future staffing, and staffing evolution is exogenous and independent of the demand process. Hence the original policy's occupancy-action masses still apply each year. We can take the exact expectation of the year's cash reward and served workload under that year's *conditional* staffing distribution. For retention probability (p), initial level i and later level j at zero-indexed year t, the probability is (p^t 1(i=j)+(1-p^t)/4). The opposite-rank case is deterministic conditional on the initial level. No sampling of trajectories is needed.

Cash is normalised NPV in the same units as the preceding experiments. Report gains are relative to that floor's flexible no-report buyer; no report fees are assumed. Staff and occupancy individual benefits are subtracted from joint benefit to obtain the interaction. Positive interaction does **not** imply joint benefit is itself positive.

## Results: strict floor relative to the flexible no-report policy

The first stage uses the original strict service floor to select a policy from its existing branch menu. Here all selections are frozen. In evaluation, expected discounted service may fall below the comparator when the staffing state changes beyond the original calibration assumptions.

| Staffing process | PPO occupancy only | PPO staffing only | PPO joint benefit | Interaction | Seed-setting pairs with expected service loss vs same blind comparator |
|---|---:|---:|---:|---:|---:|
| Permanent | −0.000072 | +0.000007 | +0.000583 | +0.000648 | 0/360 |
| Half retained | −0.000072 | −0.000521 | −0.000003 | +0.000590 | 30/360 |
| Annual reset | −0.000072 | −0.000663 | −0.000181 | +0.000554 | 30/360 |
| Opposite rank | −0.000072 | −0.001334 | −0.000945 | +0.000461 | 24/360 |

The occupancy-only comparison does not observe staffing and is unchanged by construction of the stationary marginals; numerical equivalence is confirmed by the outputs. Joint mean gain is effectively zero under 50% retention, then negative with independently changing later staff. The financial interaction between two information sources remains positive even when their joint benefit is negative. A purchaser who screens only on complementarity would miss that time horizon.

Under the strict floor no service losses occur in the permanent case. Half retention and annual reset breach the original expected-service protection versus the flexible no-report policy in 30/360 seed-setting pairs, with worst context differences of −0.20 and −0.32 percentage points, respectively. Reversing ranks gives 24/360 and a worst difference of −2.02 points. These are expected-service comparisons conditional on initial occupancy and deployability context, integrating over subsequent workload and staffing. They are not counts of patients, violations guaranteed on individual staffing paths, or empirical probabilities.

The independent calibration-based DP selection also loses joint benefit when staffing changes: +0.000563 (permanent), −0.000484 (half-retained), −0.000779 (annual-reset), −0.002121 (opposite rank). Its mean gains are not directly comparable to PPO against its own blind benchmark. The cash-only PPO results also weaken, from +0.001722 to +0.000920, +0.000663 and −0.000395. Thus the reversal is not unique to the service constraint, though the magnitude and exact sign depend on it. The original weaker delayed-policy floor's results are also saved; it is not a guarantee relative to the more flexible blind buyer.

## Operator and investor interpretation

A current staffing assessment has less value for a long-lived investment if the staff needed to use it will not be available by the time it becomes productive. Check roster durability, vacancy/attrition exposure and contract length when underwriting a purchase. The experiment is not a validation of the particular assumed six-year fraction, staffing transition law, report accuracy or hospital financial coefficients. All cases are illustrative models with fixed policy choices and the same initial marginal distributions. Annual staffing resets and rank reversal are stresses, not estimated rates. Actual staffing may respond endogenously to arrivals, wages, capital and clinical choices, none of which is identified here. This test does not show updated/reoptimised policy choices could not restore value, nor does it estimate effects on stock prices, real patient care or profits.

## Replay

From research/distress:

    python staffing_path.py --verify

Exact original-permanent replay of the existing v27 ablation table is checked against every test row, including service and constraint accounting. The actual result grids and learned policy archives are required as before; no new downloads or GPU runs. The code checks that the transition marginals preserve the uniform distribution at each year and the matched starting context. It retains all seeds, prices, service-floor variants and test contexts, with no report or policy cherry-picking. Omit --verify to regenerate results/staffing_path/detail.csv and scores.csv. Positive settings counts refer to 36 unweighted constructed scenarios, not independently observed institutions.

## Post-result sensitivity: which retention is necessary to justify a report?

After seeing the initial four processes, we evaluated retention on the fixed grid 0, 0.05, ..., 1, preserving all branches and test weights. No rules are reselected. Within each of the original test settings, each year's expected reward conditional on initial deployability is the uniform mean of four staff-state rewards plus p raised to that year's zero-indexed time multiplied by the difference between the initial-state reward and the mean. The same applies to expected service. Sum these six annual values with the original discounts (already in the accounting vectors), and compare identical initial report label probabilities under the same process against the appropriately matched blind comparator. The annual probability of keeping the previous draw before the possible redraw is p. The chance that the actual next-year fraction equals the current one is (1 + 3p)/4, because a redraw can select the same fraction.

The grid anchors at p=0, 0.5 and 1 reproduce the twelve comparisons per anchor from the independent stress script, including joint benefit, interaction, positive settings and shortfall counts relative to flexible blind. The new table also includes shortfall counts relative to unchanged delayed policy irrespective of the screening floor. These are expected (not pathwise) shortfalls.

With the strict service floor, the unique PPO gross break-even root is p=0.50456. Introducing a combined illustrative report fee of 0.0005 model NPV units moves the root to p=0.95721. In the weaker original delayed-floor comparison the corresponding roots are 0.13574 and 0.85385; in the strict DP they are 0.80990 and 0.98285. These roots are conditional numerical sensitivity thresholds, not evidence for how durable a real staffing configuration must be in a real hospital. The fee is hypothetical and no estimation of market report prices is attempted. Neither break-even root alone ensures the service constraint holds. Nonconstant staff states produce service shortfalls even near the high-retention end of the grid.

The mean joint benefit is a polynomial in p of degree at most five, because each of six periods has a conditional expected reward of the form mean + p^t times a fixed difference. Recover its coefficients from the 21 grid values, check reconstruction to absolute 1e-11, and compute the roots in [0,1] of gross value minus the hypothetical fee. The deterministic reversal path does not fit into this random-retention process and remains separate. For the curve and break-even tables run:

    python staffing_path_curve.py --verify

Outputs: results/staffing_path/curve.csv and break_even.csv. Both are secondary sensitivity analyses recorded after observing the anchor cases.
