# Protecting the gains from a staged order

When the direction of reporting delays is unknown, ordering both assessments
together only where information matters can be a more reliable choice than
paying for one at a time. This follow-up tests that proposition without
refitting the earlier operating policies.

The buyer can see the current construction quote and the assumed persistence
of displaced demand. The original action menu and purchase screen remain
fixed. A second report is assumed 90% timely overall, but the allocation of
late reports across low and high true usable staffing is unknown. We consider
85% / 95%, 90% / 90% and 95% / 85% conditional timeliness. The first report
and simultaneous orders remain timely. The buyer pays for a late second
report and does not infer staffing from its delay.

## A rule fixed before the held-out comparison

For each quote, persistence and trained-controller combination, calculate the
expected difference in net value between staging and selective parallel
purchase under each of the three timing assumptions. Use only the original
four calibration economics. Stage if the worst of the three differences is
greater than zero (tolerance 1e-9); otherwise buy both immediately. Inactive
cells remain inactive. The two reports retain the same fees, information
quality, and feasible action maps.

At uniform 90% timeliness, staging has positive expected value over matched
purchase in **61 of 72** eligible calibration cells. Requiring a positive
gain under all three allocations reduces this to **zero**. The robust
cell-wise rule orders together in all 72 eligible cells and buys neither
in the other 18. This is a result within the two-option menu, not a rule about
all forms of diligence procurement.

## Held-out results

| Low / high staffing timeliness | Original staged | Uniform gate | Deadline-robust gate | Common allocation gate |
|---|---:|---:|---:|---:|
| 85% / 95% | +118.48 | +105.38 | 0 | +2.12 |
| 90% / 90% | +34.53 | +33.47 | 0 | +0.24 |
| 95% / 85% | −49.41 | −38.44 | 0 | −1.63 |

Values are incremental mean NPV relative to selective parallel purchase,
expressed in millionths of a model unit. All choices are frozen before testing
the same 36 out-of-calibration settings and 10 trained controllers. The
parallel buyer in this menu earns +182.88 millionths over buying neither,
with 91.83% pooled discounted service covered. The robust rule inherits these
returns. In the worst allocation the original staged buyer earns +133.46
millionths over buying neither, despite trailing parallel purchase.

The uniform gate stages in the 61 cells that would benefit in calibration
*if* delays were uniform. Its benefit under actual uniform delays is
slightly lower than the original staged rule, and it remains exposed to
selective delays.

An exploratory second check allows the adverse allocation to be common
across all nine quote/persistence cells of a controller, rather than chosen
against it cell by cell. Exact enumeration of up to 512 schedules per seed
gives the best deterministic schedule within that controller's menu. This
can hedge losses in one context with gains in another. It selects only four
staged cells, all in seed 168. The calibration worst mean of +0.86 millionths
across controllers becomes −1.63 millionths on test. The different random
seeds are training replications; they have not been pooled as if they were
separate hospitals. This does not demonstrate generalisable diversification.

The positive results relative to buying neither still depend on the
simulated economics and equal weights. In the 36 test settings, the parallel
buyer underperforms buying neither in 14 setting means even without a
timing disadvantage. The robust gate protects against the specified delay
allocation by choosing the matched comparator, not against business
uncertainty, poor report accuracy, costly parallel execution, or unexpected
staffing changes. Nor does this comparison optimise the original screening,
the first action, or the interpretation of non-arrival.

## Reproduction

Run `python robust_deadline.py --verify` from `research/distress`. All
calculations integrate the reported labels and underlying six-year demand
model exactly. The script reconciles the held-out values for the original
staged and matched cases with `risk_timing.py`'s independent path-wise
results. It reads the same frozen controllers and four calibration cases.
No new data, network connection, retraining or GPU is needed.

* `results/robust_deadline/rules.csv` gives the calibration means and the
  binary choices for each of the 90 observable cells.
* `summary.csv` gives mean returns, fees, pooled service and the distribution
  across economic settings. `settings.csv` shows the individual setting
  means. The latter are not additional observations from hospitals.
* `robust_deadline_protocol.md` records the primary conditional rule and
  separately identifies the post-result common-allocation and uniform
  calibration sensitivity.

