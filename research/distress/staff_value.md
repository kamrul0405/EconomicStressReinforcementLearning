# Staffing verification: when should a hospital buyer pay to accelerate information?

## Research question and prospective test

The previous tests found that accelerated occupancy reporting is not always worth more than a flexible buyer who simply reconsiders purchases. The incremental value of a true occupancy signal changed with the fraction of spare bed capacity that could actually be staffed. We therefore investigate whether a purchaser could use information about staffing *alongside* or *instead of* occupancy.

The scenario design and primary test were written in `staff_value_protocol.md` before calculating the new results. This is an extension to the simulation, not an observed model of actual hospital staffing. One network-wide deployability fraction is fixed within each six-year case and reflects the fraction of nominally spare beds convertible to staffed capacity. The staffing label distinguishes fractions below 0.10 from those at or above it. This threshold and the label accuracy are assumptions. Neither is empirically estimated.

A report package is selected prior to the first decision, independently of the reports and underlying context. Four alternatives are neither report, B's occupancy report, binary staffing audit, and both. B's occupancy report is exact within the existing model; the staffing audit has equal sensitivity and specificity of 80%, with 60% and perfect binary accuracy as robustness cases. Errors conditional on the true staffing class are independent of occupancy, demand and the economic setting. The complete occupancy profile is revealed from year two, irrespective of the selected package. No future load is disclosed. No exact staffing fraction or emergency rate is ever observed.

### Common action library

For each of the ten previous PPO paired seeds, form a common menu of eleven policy branches: the original delayed controller plus each of the five possible initial actions paired with either delayed or early-B PPO from year two onward. Including all five actions avoids giving an information package a restricted menu based on what previous training happened to select. The current quote is known by all policies. The first report may change which branch is used; the selected policy then responds to true occupancy and actual load from year two without incorporating additional staffing data. No PPO weights are updated and the controller does not forecast future load.

This is model-based screening of reinforcement-learned continuation policies, not a newly trained policy. The screening model averages two deployability fractions (0.055 and 0.185) and two emergency rates (0.28 and 0.42), each with equal weight. For each observable label and known persistence, candidate branches are evaluated using the posterior over these four settings and the twelve occupancy-persistence contexts. A noisy staff label retains both staffing levels in support, with posterior weights determined by its likelihood; an exact binary label excludes the contradictory half of the calibration scenarios. Every candidate must meet or exceed delayed PPO's expected discounted service in every calibration context compatible with the observation. Among safe branches the highest conditional expected NPV is selected; a fixed delayed controller remains feasible and is retained on ties within 1e-9.

Each full policy is evaluated with exact forward probability propagation and exact integration of report noise. The code checks indistinguishable first actions and probability mass, so hidden variables cannot leak into the branch selection.

The frozen rules are then evaluated on 36 previously unused economic settings:
- Deployability: 0.025, 0.085, 0.13, 0.28.
- Emergency price: 0.23, 0.37, 0.49.
- Capital cost (the quote): 0.045, 0.09, 0.135.

Every axis level differs from prior grids; 360 seed-setting pairs result for each arm/accuracy. All settings receive equal weight as a stress design, not actual future probabilities. Test deployability and emergency cost are held hidden when selecting branches; the quote is available to the buyer conditional on its being posted. A signal-specific report fee is not yet deducted; compare the incremental values with the fees before deciding whether to purchase reports.

An additional planning comparator uses the exact delayed-information dynamic programme on the arithmetic mean cash rewards across the four calibration settings, with known quote. Its menu comprises that same original delayed planner plus each first action with its continuation from year two. It does not use learned policies. A separately optimised constrained planner at every stress setting could perform better, but would also know parameters not available to this buyer. The comparator's service floor is its own delayed planner, so level comparisons across algorithms do not isolate optimisation quality.

## Prospective results (80% staffing classification)

| Policy menu | PPO gain over flexible no report: calibration | PPO gain over flexible no report: new test | New test: settings with positive mean gain | New test: service share | Seed-setting pairs with context service below fixed delayed comparator |
|---|---:|---:|---:|---:|---:|
| Neither | 0 | 0 | -- | 91.37% | 3/360 |
| B occupancy | +0.000486 | +0.000095 | 18/36 | 91.46% | 0/360 |
| Staffing | +0.000431 | +0.000132 | 8/36 | 91.52% | 6/360 |
| Both | +0.001256 | +0.000762 | 24/36 | 91.77% | 0/360 |

All report packages are screened against the same seed-specific fixed delayed baseline in calibration. On held-out economics, neither (flexible blind) and staffing-alone gates can still fail the service constraint; the worst individual conditional loss for either is 1.71 percentage points. With both reports, none of the 360 seed-setting pairs loses discounted service relative to fixed delayed PPO in any of the 12 contexts, even conditional on a particular report outcome. It is not generally guaranteed.

The value of both reports exceeds their separate mean effects by +0.000535 (0.000762 minus 0.000095 minus 0.000132). All figures are normalised model units. There are still twelve settings in which the joint report gives a negative mean incremental NPV even before report fees. The matched DP screen reproduces the ordering: occupancy alone -0.000047, staffing alone +0.000291, both +0.000563; its interaction is +0.000319. Joint-report PPO gains are positive in both earlier and fresh seed groups (+0.000510 and +0.001014), but staffing alone changes sign (-0.000015 versus +0.000278). No confidence interval for a universal effect is implied.

With a statutory performance constraint or service obligation, a buyer may find two signals more useful than either alone because they jointly establish which branch is feasible or attractive. This can differ from financial gains under unconstrained choices.

### What changes if the screening rule is wrong?

| Accuracy used to construct the policy (and in the test) | Staffing alone: gain over flexible no-report | Both reports: gain over flexible no-report | Report interaction | Joint-report seed-settings with at least one context loss versus fixed delayed |
|---|---:|---:|---:|---:|
| 60% | +0.000055 | +0.000123 | -0.000026 | 0/360 |
| 80% | +0.000132 | +0.000762 | +0.000535 | 0/360 |
| Perfect binary | +0.001244 | +0.002565 | +0.001227 | 48/360 |

Better measurement allows larger portfolio changes under the calibrated support, but also creates sharper dependence on that support. A perfect low/high label is not an exact staffed-bed count. In 48/360 seed-setting pairs the perfect binary screen falls below delayed service in at least one context, with a worst loss of 4.92 percentage points. This occurs because novel deployability within the reported bin lies outside calibration. Conversely a noisy signal preserves both calibration categories in the floor constraints.

An audit specified at 80%, but actually 60%, drops the joint-report mean gain to -0.000117 before report fees. If the same conservative rule receives a perfect binary label, gain rises to +0.001641 without any observed service-floor failure against fixed delayed PPO. Both are evaluated without retraining the rules.

## Exploratory ablation: is the interaction operational or solely financial?

This ablation was added after the prospective results. Keep the menus, priors, held-out grid and 80% report noise fixed. Remove every service constraint to create a cash-only buyer; alternatively, strengthen the floor to protect the flexible no-report policy rather than the original delayed controller. Re-select each arm within its corresponding model, including the cash-only no-report comparator, then compare the same 36 stress settings.

| Service constraint | Occupancy value | Staffing value | Joint value | Joint less sum of separate values |
|---|---:|---:|---:|---:|
| None | +0.000915 | +0.001282 | +0.001722 | -0.000475 |
| Match original delayed controller | +0.000095 | +0.000132 | +0.000762 | +0.000535 |
| Match flexible no-report controller | -0.000072 | +0.000007 | +0.000583 | +0.000648 |

The interaction changes sign. It is negative for the cash-only planner, and positive for both operationally safeguarded menus. Its sign repeats in both seed groups, and in the mean-reward DP comparator (-0.000407 without floor, +0.000319 with either floor). This suggests **constraint-dependent complementarity**, not a universal property of healthcare assets. With 80% reliable staff classification, the case for buying two reports is different if reductions in service are prohibited. It is an exploratory result in a deliberately simplified setting.

The choice menu with the original delayed floor safeguards a weaker baseline: with both reports it harms at least one context in 21/360 seed-setting pairs relative to the flexible no-report buyer (worst loss 15.58 percentage points), despite never losing service relative to the fixed delayed buyer. Strengthening the floor to compare with the flexible no-report policy prevents these losses under the simulated test; the new joint-report menu has no context or conditional-label loss versus flexible blind in all 360 and yields 91.83% pooled service. It retains three seed-setting pairs with losses relative to the original delayed policy (inherited from the blind benchmark's own out-of-calibration error). The staffing-only strict floor still violates flexible blind's expected service in 3/360. Unconstrained joint reports fall below flexible blind's expected service in 201/360 seed-settings; overall service is 90.16% versus 90.80% for the matching unconstrained no-report benchmark.

Why can this happen? For seed 21 at quote 0.09 and persistence 0.9, buyer choices with neither report, B occupancy alone, or staffing audit alone keep expansion at B. When both reports arrive and B is reported low-occupancy while the staffing audit predicts high deployability, it expands A instead (the original delayed PPO continuation is used thereafter). Neither observation on its own changes that decision. This is a worked example of a selected policy in the setting, not a recommendation to purchase equipment.

Mean interaction conditional on deployability also changes in the original constrained design (-0.003126, -0.000407, +0.002053, +0.003621 for the four fractions in increasing order): the joint portfolio creates no mean NPV advantage at the two lowest fractions, while exhibiting a favourable mean increment at the other two. These are four stress blocks, not observed staffing data or a validated switch point.

## Reproduce and audit

From `research/distress`:

```
python staff_value.py --verify
```

This regenerates the primary results and all ablation values, checking numeric equivalence against the saved CSVs. All continuation policies are reloaded and checked against logits, final exact-valuation trace and admissibility, as in `robustness25.py`. Forward mass and observational equivalence are independently verified. Evaluation is exact conditional on the synthetic environment, using no GPU, new policy training, network connection or actual patient records. Primary `values.csv` contains 6,336 outcomes; `rules.csv` stores the decisions; `ablation.csv` and `ablation_rules.csv` contain the exploratory three-floor comparisons. `branch=0` is unchanged delayed policy; PPO branches 1--5 specify actions 0--4 followed by delayed PPO, branches 6--10 actions 0--4 followed by early-B PPO (the DP menu uses only 0--5). For the recorded policy rules, rho=0,1,2 corresponds to actual persistence 0,0.5,0.9; label -1 means unavailable, 0 low and 1 high. `label_losses` counts context and possible report-label combinations, not independent observed patients. `context_losses` integrates over the report label distribution; `blind_context_losses` uses expected no-report service, in the matching floor's no-report menu. Tiny negative values from floating point arithmetic are ignored with stated numerical tolerances.

The results test the consequences of hypothetical reports around an irreversible financing decision. They do not model clinical prioritisation, staffing shortages over time, correlated report errors, financing constraints or actual report costs, and cannot establish effects on hospital profits, patient outcomes or listed-issuer returns.

