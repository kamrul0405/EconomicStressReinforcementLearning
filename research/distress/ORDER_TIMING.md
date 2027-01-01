# The value of waiting for the first report

**Decision note | Healthcare capital allocation**

For a hospital network considering an expansion, a vacant bed and an available clinical team answer different questions. Neither fact by itself says whether the site can take the next referral. That distinction creates a reason to sequence the purchases, but also a reason to decline them altogether.

## A worked order

In an illustrative case, hospital A expects 60% of the extra work. B expects the rest. The buyer knows the construction quote and the assumed persistence of demand. It can order a high/low occupancy report on B, a staffing assessment with 80% sensitivity and specificity, both, or neither.

| First result | Next step | Expansion |
|---|---|---|
| B is already busy | Stop. No staffing assessment needed. | B |
| B has room | Check staffing. Usable capacity is likely low. | B |
| B has room | Check staffing. Usable capacity is likely high. | A |

The last two rows share the same occupancy result. Only the staffing assessment changes the order. This is a logged example at a 0.09 construction quote and 0.9 demand persistence, seed 21, under equal report prices of 0.00025. It does not establish that occupancy should always come first. [Decision table](results/sequential_reports/rules.csv)

## What the comparison pays for

Both buyers can decline. The fixed buyer chooses its package from the quote and persistence before any result. The sequential buyer may commission a second report after the first result. Both use the same choices of initial action and trained continuation policy, and check service against a flexible buyer with no early information. These comparisons reuse the same economic stress settings. No policy was selected using the setting's realised outcome.

| Stable staffing | Mean number ordered | Mean reporting fee | Net gain vs buying neither |
|---|---:|---:|---:|
| Neither | 0.000 | 0.000000 | 0 |
| Always both | 2.000 | 0.000500 | +0.000083 |
| Choose a package in advance | 1.489 | 0.000372 | −0.000017 |
| Allow the first result to change the second purchase | 1.200 | 0.000300 | +0.000283 |

These are normalised units, not dollars or percentages of a hospital's budget. The sequential rule matches the gross return and expected service of always buying both at these prices. Its fee is **40% lower than always buying both, but only 19.4% lower than choosing a package in advance**. Relative to the latter, avoiding fees contributes just 0.000072 of its 0.000300 gain; the remaining 0.000228 comes from different decisions. It beats that package in 33 of 36 settings but beats buying neither in only 22. The analysis of fees and policy timing is in [sequential_reports.md](sequential_reports.md).

## Two ways a good-looking purchase fails

**The report arrives after the order.** We hold decisions and fees fixed. The first report and reports ordered together arrive on time. When the sequential second report is late, the buyer still pays and falls back to the action available with just the first result. Delays are independent of the report result, workload and costs. If p is the probability of on-time delivery when a second report is requested, expected net gain is p times the timely result plus (1−p) times the late result. Replaying both endpoints gives:

| Comparison | Second always late | Second always on time | On-time share needed to tie |
|---|---:|---:|---:|
| Sequential less neither | −0.000372 | +0.000283 | 56.8% |
| Sequential less fixed | −0.000354 | +0.000300 | 54.1% |
| Sequential less always both | −0.000455 | +0.000200 | 69.5% |

At 60% timely delivery the sequential rule still beats buying neither on average. It nevertheless loses to ordering both at once. The thresholds describe the frozen rule; a buyer anticipating delays might choose a different policy. [Calculation](results/case_balance/deadline.csv)

**The staffing assessment goes stale.** Keep the distribution of usable staffing unchanged in every year, but change how long the first reading stays informative. Reports are timely again. The chart compares net present value after fees against buying neither. Units are thousandths of one model unit.

![Report purchase decisions under changing staffing](results/case_balance/order.png)

With independent annual redraws, the sequential buyer is 0.000746 ahead of the fixed buyer and 0.000481 behind buying neither. Even selecting the better paid service can destroy value. A service shortfall relative to the flexible no-report alternative occurs in at least one context in 30 of 360 seed–setting pairs under annual redraws. [Staffing transitions](staffing_path.md) · [Chart values](results/case_balance/order.csv)

## The result is sensitive to the hospitals being modelled

The earlier interaction compared the joint gain with the sum of the individual gains. Under the delayed-policy service benchmark it averaged +0.000535, against −0.000475 without a service minimum. Looking case by case, eight settings change from negative to positive, four the other way, and 24 retain their sign. Excluding the nine settings with 28% usable spare capacity reverses both average signs. This is a sensitivity analysis, not a reason to discard those settings.

[Reweighting diagnostics](results/case_balance/deletions.csv) exhaustively omit each level of each of the three grid axes in turn. Trained policies, information and actions are unchanged. These stress settings do not estimate a distribution of real hospitals.

## Checks before committing capital

1. Identify the last cancellable order. If it stays the same under every possible first result, identify what additional information could still justify the fee.
2. Verify the turnaround promised for the second assessment and how long the underlying staffing commitments last. Request dated rotas by specialty and agency renewal terms rather than relying on annual headcount.
3. Compare with declining the proposal. Check both the network's expected bill and whether access deteriorates in individual scenarios. The [matched training and service-screen test](continuation_shift.md) shows why higher average profit alone is an inadequate approval rule.

## Audit

Run from research/distress with the pinned research dependencies:

~~~text
python case_balance.py --verify
python report_order_plot.py --verify
python cutoff_risk.py --verify
~~~

To regenerate the exact net comparisons and graphic, omit --verify. The cutoff and composition checks are exploratory. They do not assume order deadlines or employee turnover rates observed in hospitals. The [underlying report choice protocol](sequential_reports_protocol.md) and [staffing scenario plan](staffing_path_plan.md) document the corresponding primary comparisons.

