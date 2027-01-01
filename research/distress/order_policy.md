# Choosing the reporting order before either result arrives

The [exact-tree certificate](branch_certificate.md) showed that, with balanced report marginals and equal prices, either report order can reproduce all on-time investment decisions at the same fee. The financial consequences of a late second report were different. This motivates a procurement rule which decides whether to bypass staging before the first report is purchased.

The [prespecified test](order_policy_protocol.md) reuses the original calibration distribution and 36 non-calibration economic settings. These settings were already used in the earlier work. It is a prospective policy selection within the existing model, not independent external validation. We freeze the operating-policy menu and let a buyer choose among six initial options: neither report, only occupancy, only staffing, both together, occupancy first, staffing first.

The price is known to both buyers. Each report costs 0.00025 model units. The first report and both parallel reports arrive on time; a second staged report has a known 90% chance of timely delivery. A late second report still incurs its fee and cannot affect the investment. Let the gross discounted value of the both-report plan relative to the first-only plan be Δ conditional on the first result. The second is ordered only if

    0.90 × E[Δ given first result] > fee.

The first result is not visible when deciding which report to order first. If the second result arrives late, the buyer uses its calibrated first-only response. Both responses satisfy the original calibration service floor relative to the same flexible no-report policy, separately, not merely on average over the chance of late delivery.

## Main result

In the 90 PPO seed–quote–persistence decisions before either report, the mixed rule chooses neither in 18, parallel orders in 11, occupancy first in 51 and staffing first in ten. The exact-DP continuation comparator chooses neither twice, parallel twice, occupancy first four times and staffing first once (nine decision cells).

| PPO buyer | Fees | Net gain vs neither | Service change vs neither (percentage points) |
|---|---:|---:|---:|
| Neither | 0 | 0 | 0 |
| Best fixed package | 0.000372 | −0.000017 | +0.562 |
| Selective parallel | 0.000400 | +0.000183 | +0.458 |
| Original staging | 0.000300 | +0.000217 | +0.428 |
| Delay-aware mixture | 0.000315 | +0.000227 | +0.437 |

At 90% actual on-time delivery and the original equally weighted scenarios, the mixed buyer improves mean net return by 0.000009 over original staging. It nevertheless loses in 20 of 36 settings (worst −0.000589). Compared with selective parallel orders, the mean gain is 0.000044, and the buyer wins in 18 settings and loses in 18. Compared with the best calibration-fixed package, it gains 0.000244 on average but wins in only 23 settings. The DP continuation benchmark's mean improvement over original staging is 0.000005, and it loses in 19 of 36 settings.

The extra purchase fee of 0.000015 relative to staging therefore brings a small mean gain, not a robust dominance result. The expected service fraction is 0.010 percentage points higher than original staging but 0.125 points lower than the best fixed package. Across the 360 seed–setting pairs, the mixed buyer never breaches expected service relative to the no-report policy, including individual possible report outcomes and arrivals. This is a check against the selected benchmark, not an absolute clinical-service guarantee.

## Prior and delivery stress

The rule is calibrated once at balanced occupancy and staffed-capacity priors. To test sensitivity, we alter the equally weighted test distribution, not the hidden quantities available to the acquisition policy. The likelihood of high B occupancy becomes 0.20, 0.50 or 0.80; the likelihood of staffed deployability at least 10% becomes 0.25, 0.50 or 0.75, preserving the balance within each low/high bin. A occupancy, persistence, emergency costs and quotes remain equally weighted and both signals retain their original characteristics. The labels are integrated conditionally on each true scenario. The values below are mean PPO net gains in millionths of a model unit.

| High B occupancy | High staffed deployability | Gain vs neither | Gain vs original staging |
|---:|---:|---:|---:|
| 0.20 | 0.25 | −593 | −12 |
| 0.20 | 0.50 | +253 | −15 |
| 0.20 | 0.75 | +1,099 | −18 |
| 0.50 | 0.25 | −147 | −9 |
| 0.50 | 0.50 | +227 | +9 |
| 0.50 | 0.75 | +600 | +27 |
| 0.80 | 0.25 | +299 | −6 |
| 0.80 | 0.50 | +200 | +33 |
| 0.80 | 0.75 | +101 | +72 |

The mixed rule underperforms the original staging rule in five of the eight shifted prior combinations, underperforms selective parallel in three, and loses money relative to neither report in two. The DP continuation comparator loses to buying neither in four shifted combinations. No choices have been refitted to the alternative beliefs.

If actual second-report delivery falls from 90% to 80%, again without changing the rule, the PPO mixed buyer's +0.000227 gain over no report falls to +0.000186. Its gain over selective parallel shrinks from +0.000044 to +0.000003. At 100% delivery, the rule loses 0.000015 relative to original staging: unnecessary parallel orders cost more once delay risk disappears. If every second report arrives too late, the mixed buyer still does better than original staging but loses to neither report and selective parallel. Neither average net improvement nor superiority to another report buyer demonstrates that a procurement audit earns its fee.

The mixed buyer has no positive-probability expected or conditional service breaches against its no-report comparator anywhere in this prior/delivery test. Because these reweight existing scenarios and labels, this result does not establish safety beyond those conditions. The model cannot measure individual patient harm.

The useful distinction is the one between a small extra refinement and a robust information advantage. An ex ante ordering rule can account for both fees and timely delivery; however, its ranking remains dependent on which hospital constraints it was calibrated to expect. Estimating the prevalence and persistence of a local staffing bottleneck is a separate problem from finding an optimal report order for a known distribution.

## Reproduction

From `research/distress` run `python order_policy.py --verify`. Omit `--verify` to regenerate the four output tables. No new GPU training or network connection is required. The code checks that report and fallback actions ignore every unobserved label, all timely and late responses satisfy the calibration floor, the mixed decision attains the calibrated route maximum within tolerance, and the original fully timely and fully late results reconcile with retained independent cutoff files. It also reconciles the original fixed/no-report comparators.

- [Frozen rules](results/order_policy/frozen_rules.csv) enumerates all purchases, branch IDs and fallback branch IDs.
- [Detail](results/order_policy/detail.csv) records every seed, economic setting, report option, occupancy weight and delivery probability.
- [Summary](results/order_policy/summary.csv) records weighted aggregate effects across all prior and delivery changes, including results specific to each quote. Difference columns compare the stated rule against the named alternative.
- [Settings](results/order_policy/settings.csv) compares the mixed policy to each alternative per economic setting for the nominal priors/delivery case. The 36 settings are stress-test cases, not 36 hospitals or observed contract outcomes.
