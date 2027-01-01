# Which decisions justify waiting for a staffing report?

Half the fee saving against ordering both reports comes from a decision the network can make **before either result arrives**. The remainder depends on waiting for the first result. Comparing those steps separately changes the delivery standard at which staging pays.

## A parallel order with the same starting decision

For a known expansion quote and demand persistence, list the four operating plans the buyer would follow after seeing every combination of occupancy and staffing results. If all four match the no-report plan, order nothing. Otherwise order both together. A plan includes the first capacity action and its continuation, so even a change that affects only future decisions counts.

This screen uses the calibrated plan table, not the actual report labels or test returns. It was devised after reviewing the [primary experiment](sequential_reports.md), so this is an exploratory comparison, not independent validation. The primary fixed-package rule still matters: it chooses between neither, either report alone or both on expected net value in calibration. The new parallel rule asks a narrower question: how much is the option to stop after one result worth when the same decisions receive attention?

The screen starts in 72 of 90 cells (ten policy pairs, three quotes and three persistence levels), exactly matching the sequential buyer. All 360 combinations of cell and possible report labels select the **same operating plan** under selective parallel, staged and unconditional joint orders when both results are timely. Separately, gross return and expected service reconcile on all 360 pairs of policy seed and economic test setting. These two counts refer to different grids.

| Purchase rule | Mean orders | Fees | Net gain over neither | Expected workload served |
|---|---:|---:|---:|---:|
| Neither | 0.00 | 0 | 0 | 91.37% |
| Package selected in advance | 1.49 | 0.000372 | −0.000017 | 91.93% |
| Both every time | 2.00 | 0.000500 | +0.000083 | 91.83% |
| Both when the plan can change | 1.60 | 0.000400 | +0.000183 | 91.83% |
| Staged | 1.20 | 0.000300 | +0.000283 | 91.83% |

Each report costs 0.00025 in simulated discounted units. Screening avoids 0.40 orders per decision. Staging avoids another 0.40 because half the occupancy results on started orders make the staffing check unnecessary. This second step saves **25% of the screened bill**, compared with a 40% saving for both steps together against unconditional orders. Neither figure is a percentage return on invested capital.

## An average turnaround rate can give the wrong answer

Under [the original timing assumptions](ORDER_TIMING.md), a late staffing check is paid for but cannot affect the decision. The buyer acts on occupancy alone. Parallel reports arrive in time. All operating and ordering rules remain fixed. With a common on-time probability p, the staged gain over selective parallel is:

    0.000100 − (1 − p) × 0.000654690

The first term is the fee saving. The second is the expected loss from late results. Staging breaks even at **84.7%** on-time delivery against selective parallel, rather than 69.5% against always ordering both or 56.8% against neither. At 80% on time it still adds 0.000152 over neither, but selective parallel adds 0.000183. The screened buyer can therefore reverse the decision without changing a single clinical or financial input.

A missed deadline need not be equally costly at every quote. We keep the share of late **second requests** constant and allocate delays across construction quotes. Values below are staged net value minus selective parallel in millionths of one model unit. Positive favours staging.

| On time overall | Uniform delays | Low quote only | Middle quote only | High quote only |
|---|---:|---:|---:|---:|
| 80% | −30.9 | +27.9 | −120.3 | +22.6 |
| 90% | +34.5 | +63.9 | −10.2 | +61.3 |

At 90% overall, concentrating delays in the middle quote means 25.7% of its second requests are late and all other requests are timely. The middle quote accounts for 38.9% of second requests. Delays are independent of the hidden state within each affected quote. No buyer sees future outcomes. The separate dynamic programming menu also switches sign at 90% (+36.2 to −6.9); its uniform break-even rate is 84.1%. At 80%, concentrating all misses on the low quote does not reverse the dynamic programming result. The high quote has too few dynamic programming requests to absorb all misses at 80%, so that combination is omitted.

For a procurement review, record the delivery date against the last date a capital order could change, and examine which projects missed it. The break-even rate is a sensitivity of this particular grid, not a hospital performance target. It assumes stable staffing, equally weighted scenarios, exact occupancy, an 80%-accurate staffing classification, no penalty for waiting beyond the lost information, and no price premium for parallel delivery. It does not measure patient outcomes.

## Reproduce offline

From `research/distress`, run `python matched_start.py --verify` (standard library only). Omit `--verify` to regenerate the three CSVs. The script reads [frozen plans](results/sequential_reports/rules.csv), [model evaluations](results/sequential_reports/values.csv) and [deadline outcomes](results/case_balance/cutoff.csv). It does not retrain a policy.

- [Plan checks](results/matched_start/gates.csv): the two branch digits index the occupancy and staffing labels, respectively. The persistence index is the scenario index, not a probability.
- [Comparison and break-even calculations](results/matched_start/comparisons.csv): the final column compares staging at 80% delivery with each timely comparator. Empty entries denote an undefined fee ratio or a self-comparison.
- [Concentrated delays](results/matched_start/delivery.csv): request shares, miss rates, values and service fractions for both methods. The parallel comparator is the screened order throughout.
