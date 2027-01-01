# Train the continuation policies under uncertainty, then protect service

We retained the earlier staffing-report problem and changed only the training reward of its PPO continuations. The prospective comparison is in `continuation_shift_protocol.md`. Both occupancy-only and staffing information are optional; choosing a report package does not reveal its result, future demand, true usable spare capacity or emergency price. The construction quote is known to the menu screen in every reporting arm. At year two all arms receive the true occupancy profile. The PPO continuation acts on occupancy, load and installed assets, but not the exact hidden economics or staffing label.

## Matched new training

The new late-report and early-B policies each train on arithmetic mean rewards over the 12 combinations used by the screen (two usable-spare fractions, two emergency costs and three known-at-screen construction quotes). Each arm has the same five original seeds and 7,854,210 active transitions per fit. This adds **78,542,100** active transitions on the RTX 5070 Laptop GPU (10 fits, 18.56 seconds wall time measured during this run). The model has unchanged transitions and no economic feedback to the continuation, so reward averaging corresponds to optimising the expectation over hidden economic conditions for that policy class. The 36 separate test scenarios were not used in training or selecting the branches. Unlike the original staffing study, only the five seeds matched to these new fits enter both sides of this comparison.

For each seed, hold the archived delayed PPO constant as the original service comparator and branch zero. Both menus have ten additional branches: every feasible first action and either the late- or early-B continuation. The original menu uses the nominal-policy logits and the new menu uses the new paired logits. All report arms within a menu use exactly the same branches. This distinction ensures baseline service does not get easier when training changes. The financial valuation and the service screen initially both use the original calibration support. In the supplementary checks the screen instead preserves the flexible blind policy's expected service or removes the constraint entirely.

| Held-out mean NPV gain vs each menu's equally flexible no-report arm, normalised units | Original PPO | Recalibrated PPO |
|---|---:|---:|
| B occupancy report | -0.000117 | +0.001185 |
| 80% reliable staffing audit | -0.000015 | +0.000190 |
| Both reports | +0.000510 | +0.002298 |
| Joint minus the sum of separate gains | +0.000642 | +0.000923 |

The interaction remains positive in all five paired seed means under the original delayed service constraint, but is positive in only 21/36 of the recalibrated test setting means. Without any service constraint the mean interaction is negative under both training designs (-0.000558 and -0.000565, respectively), with none of the five seed means positive. If the service floor instead protects the flexible blind menu, the recalibrated mean interaction remains positive (+0.000898). These are sensitivities of a finite synthetic test grid, not independent statistical replicates of healthcare markets.

**Operational fragility:** the recalibrated menu increases gross joint-report value but fails the original delayed service floor in at least one scenario in 45/180 seed-setting pairs, versus none for the nominal menu. This occurs even though the service constraint holds across all fitting support and mean test service rises from about 91.82% to 91.86%. A stronger flexible-blind floor still has 33/180 seed-setting pairs with a breach relative to that comparator on the disjoint test grid. A constrained decision needs broader credible physical support, not simply better RL returns.

## Exploratory wider service constraint

After observing these failures, we froze both the newly trained policies and all valuation inputs, and modified only the service feasibility test (see `continuation_shift_guard_protocol.md`). We used a regular 98-point grid covering 0 to .35 deployable capacity, chosen with 97 intervals so its interior values do not coincide with the formal held-out deployability values. At each point the branch must meet expected discounted service against the fixed original delayed comparator for all compatible true contexts. Report errors follow the same stipulated reliability. Exact physical capacity is never revealed to the selection rule. Because service under each fixed branch is independent of prices, the new screen needs only deployability variation; its financial branch scores still use the original 12-model calibration and all arms (including the no-report choice) face the same expanded screen.

| Recalibrated continuation menu, held-out values | No service floor | Original four-setting service floor | Wider service-only screen |
|---|---:|---:|---:|
| Flexible no-report NPV | .061269 | .048505 | .048101 |
| Joint-report NPV | .063297 | .050803 | .048438 |
| Joint-report gain over own equally screened no report | .002029 | .002298 | .000337 |
| Joint-report interaction | -.000565 | .000923 | .000469 |
| Joint-report pooled service | 88.40% | 91.86% | 91.78% |
| Joint-report seed-settings with a service loss vs original delayed PPO | 156/180 | 45/180 | 0/180 |

The broader service screen eliminates observed losses against the delayed comparator, including label-conditional service losses. The same selected branches also meet the expected service floor at all 97 unused grid midpoints. But the gross value of both reports relative to the equally screened blind menu falls by **85.3%** versus narrower screening. Compared to the unconstrained menu, lower financial value cannot be attributed solely to the reports: the underlying allowable actions have changed. Neither the midpoint test nor the repeated stress replay guarantees coverage throughout a continuous interval, service on every path, the clinical quality of treatment, or real-world safety. The wider screen was motivated by already-observed held-out failures, so its use on those same stress settings is explicitly exploratory rather than a new independently held-out validation. No fee for a report is charged; any gross model-unit gain can be lost to implementation costs.

## Reproduce and audit

From `research/distress`, using existing dependencies and original frozen actors:

    python continuation_shift.py --verify
    python continuation_shift_guard.py --verify

These commands score the same archived weights and regenerate all tables for comparison, without a GPU or network. The first verifies original nominal results against `staff_value/ablation.csv` for the matched five seeds, valid actions and information aliases, final training budgets and exact training-support NPV against frozen logits, and service constraints under the training/calibration assumptions. The second uses independent unused midpoints for the service support check. Both commands completed successfully. `continuation_shift.py --train` starts the ten GPU fits only in an empty output directory, to preserve archived weights; normal execution without `--train` regenerates scores from the frozen new actors. `training.json` records the actual runtime and hardware; each `.npz` records logits, critic, greedy policy and training history. `values.csv` and `guard_values.csv` retain setting-level results and the original delayed and flexible-blind comparisons. `rules.csv` and `guard_rules.csv` retain branch choices by permitted financial quote, report labels and known persistence. `interaction*.csv`, `summary.csv` and `guard_summary.csv` show the joint-report contrast and service trade-offs. `guard_midpoints.csv` independently checks service at the unused midpoints. The two protocol files record the primary and exploratory designs in sequence. None of the outputs constitutes estimated issuer profitability, a causal effect, a clinical service guarantee, or an implementable investment recommendation.
