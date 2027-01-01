# Order both reports now, or one at a time?

## Prospective rule within the existing simulation

This is an exploratory decision rule motivated by the selective-lateness
experiment. Prior average results are already known. No new economic
scenario will be used to select the rule.

The buyer knows the quote, the assumed demand persistence and its frozen
PPO policy library. It does not know occupancy, usable staffing, overtime
price, the report result or future demand. The original order screen,
assuming 80% symmetric accuracy and a fee of 0.00025 per report, determines
which seed, quote and persistence combinations start an order. Keep
this screen, both-RL-branch and occupancy-only action maps, and all 20 PPO
checkpoints unchanged. The same two reports are ordered or forgone as in
the staged and selective parallel rules. The only new decision is how to
order in each eligible cell: stage, or both in parallel.

Three possible conditional timely-delivery pairs for the second staged
report (low/high usable staffing) are 85% / 95%, 90% / 90%, and 95% / 85%.
All have the same 90% marginal rate in the balanced grid. Parallel orders
and the first staged report are timely. A late second report still incurs
its charge and the original occupancy-only response is followed. No
inference is made from the missed deadline. Treat these three timing
allocations as a stress set, not estimated probabilities.

For each eligible cell, calculate its expected incremental net value from
staging versus selective parallel purchase in each timing allocation,
integrating labels and future demand exactly using the original four
calibration settings and four occupancy profiles. Take the smallest of
the three gains. Choose staging only when this minimum strictly exceeds
zero by more than 1e-9. Otherwise buy in parallel. Cells outside the
original purchase screen remain inactive. This gives the best guaranteed
conditional expected gain within this two-option menu and uncertainty
set, conservatively allowing the adverse timing allocation to vary between
observable cells. Break ties in favour of parallel order.

Freeze the binary choices. Evaluate them without refitting in the same
36 out-of-calibration stress settings, 10 seeds and 12 equally weighted
contexts used in the previous study. Compare to staging in every
eligible cell, buying both in parallel in every eligible cell and
ordering neither. Report the three expected returns, their minima, the
fraction of eligible cells staged, the fee and service consequences,
and any scenario where the calibration guarantee fails to transfer.
This is model-based decision sensitivity. The calibration lower bound does
not guarantee held-out profitability or protection against realised
service shortfalls.

Reconcile the original always-staged and selective parallel averages to
the earlier risk timing output, and verify decisions use only the four
calibration settings. Report any failures. No new PPO fit or data download
is needed.

### Exploratory portfolio check after the conditional rule

The conditional rule orders in parallel everywhere. Eleven of the 72
eligible cells can lose even under independent, uniform 90% timing;
a rule conditioned only on that assumption would stage in 61. One of the
72 cells has the opposite selective-delay worst case from the other 71.
This motivates a narrowly defined portfolio sensitivity: the allocation
of delay is now shared across all quote and persistence cells of a
single controller. The buyer must accept that some cells may lose; only
the mean over its nine equally weighted cells is protected in calibration.
Do not diversify across seeds: these are replications, not distinct
operating subsidiaries.

For each seed separately, enumerate all deterministic schedules across
its eligible quote and persistence cells (at most 2^9). Maximise the
minimum calibration mean over the three common delay allocations, counting
inactive cells as zero. A tie within 1e-9 favours staging in fewer cells,
then the first subset in fixed enumeration order. No holdout data is
involved. Freeze and test this as well as the simpler gate that stages
only where uniform 90% timing gives a positive calibration mean. These
secondary rules change only the schedule and not the information policy.
A small positive aggregate result driven by one controller would not
establish operational diversification or robustness to varying timing
across hospitals.
