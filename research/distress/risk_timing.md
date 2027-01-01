# The reports that arrive too late

A hospital group could receive nine staffing assessments out of ten on time and
still be better off ordering both reports together. In this model the deciding
factor is **which tenth arrives late**. The timing rates below are assumptions,
not measured supplier performance.

## What the buyer gains and risks

Both buyers know the construction price and how persistent demand is assumed
to be. The **matched** buyer orders both reports together only if at least one
possible result could change the plan it would follow without reports. The
**staged** buyer starts in the same cases but sees occupancy before deciding
whether to order a staffing assessment. Each report costs 0.00025 units of
discounted value. The assessment has 80% sensitivity and specificity. The
simulator holds staffing conditions constant throughout the six years.

With timely delivery the buyers choose the same operating plan on every
possible label combination. Staging cuts average purchases from 1.6 to 1.2.
That saves **25%** of the matched bill, compared with 40% of the bill for
blanket purchase. If the second report misses the deadline, the buyer still
pays and initially follows the plan based on occupancy alone. The first report
and parallel orders are always timely. This isolates the delay introduced by
ordering in sequence.

| On time: low / high usable staffing | Staged minus matched | Staged minus buying neither | Changed plan vs matched | Relative financial loss vs matched |
|---|---:|---:|---:|---:|
| 100% / 100% | +100.0 | +282.9 | 0% | 0% |
| 85% / 95% | +118.5 | +301.4 | 1.42% | 0.70% |
| 90% / 90% | +34.5 | +217.4 | 2.00% | 1.17% |
| 95% / 85% | −49.4 | +133.5 | 2.58% | 1.64% |
| 80% / 80% | −30.9 | +151.9 | 4.00% | 2.34% |

The two value columns are mean differences in **millionths of one model
unit**, not money or basis points. The last column is the probability of
earning less than the comparator under the specified scenario weights,
not the probability of a negative absolute return. High staffing means at
least 10% of nominal spare capacity is usable. Low and high staffing are
equally common among second orders. The three middle rows all meet the
same 90% aggregate turnaround target.

At uniform 90% timeliness, staging pays one fee less in 40% of decisions.
A late report changes the selected plan in only 2%: a second report is
ordered in 40%, 10% of those arrive late, and half of these misses change
the plan. Across the changed plans, the mean cost of delay is equivalent
to 13.09 fees, including instances in which a mistake is avoided. Across
the **losing** decisions alone the average loss is 53.54 fees. Staging
wins 40.45% of comparisons, ties 58.38% and loses 1.17%. In 0.62% it
covers less discounted work than matched purchase.

Under uniform timeliness, subtracting the full delay cost of 654.69
millionths times the miss probability from the 100 saved gives a break-even
on-time rate of **84.7%** against matched purchase. That calculation fails
under selective delay. In this grid a late assessment can prevent a
costly response to a misleading label when little capacity is usable.
When more capacity is usable, the missing assessment can instead prevent
a valuable change of plan. Counting missed deadlines alone therefore misses the cost of
being late.

## A missed deadline can be informative

This exploratory check changes the response, not the orders. Suppose
assessments are 95% timely for low usable staffing and 85% for high.
Before the assessment, either class is equally likely. A missed deadline
is then three times as likely under high staffing, raising the probability
of that class to 0.15 / (0.05 + 0.15) = **75%**. No late label is read.
The buyer reweights the original four calibration cases by the likelihood
of the observed event, then chooses from the same first actions and frozen
PPO continuations. The original expected-service requirement applies in
all compatible occupancy contexts, even those assigned zero weight.

Using this inference only when the deadline is missed changes 3.94% of
plans and moves the mean gain against matched purchase from **−49.4 to
+38.0** millionths. Also reweighting timely reports by their arrival and
label probabilities makes no further difference here. This is a change in
how evidence is interpreted, not a better trained controller.

The inference is costly if the direction is wrong. At actual rates of
85% / 95%, a buyer assuming 95% / 85% goes from +118.5 to **−210.3**
millionths relative to matched purchase, and earns 27.4 millionths less
than buying neither. A supplier's headline punctuality cannot establish
the direction. A practical audit would link order times and missed deadlines
to subsequently verified staffing, including cases that missed the cut-off.

## Reliability and service

A separate sensitivity assumes eight correct results in ten hypothetical
independent checks, a uniform prior and a single common accuracy for both
classes. The resulting Beta(9,3) distribution has mean 0.75. For one deployment
the exact predictive probability of a correct label is that mean. The
simulation draws accuracy from the distribution before drawing the label.
The original 80%-calibrated choices are unchanged. With timely reports,
staging then gains 69.4 millionths over no purchase; at uniform 90%
timeliness it gains 25.3. At 95% / 85% it loses 61.6. No checks were
collected from hospitals. This calculation does not quantify correlated
errors over repeated deployments of a single supplier.

An expected-service floor is not a guarantee for each realised demand
path. Even at 80% accuracy and fully timely delivery, staging covers
less work than buying neither on 0.0106% of weighted paths, despite no
shortfall in the earlier conditional expectation checks. Work is discounted
simulated demand covered, not a measured patient outcome.

## Reproduction

From `research/distress` run `python risk_timing.py --verify`. Running
without `--verify` regenerates the tables. No new training, GPU or network
connection is required. See [the protocol](risk_timing_protocol.md) for the
original design and the separate post-result response check. The calculation
reads the two frozen controller families, the original report rules and
calibration data. It checks the old results in
`results/case_balance/cutoff.csv` for all 360 seed and setting combinations.

* **summary.csv** integrates 729 possible six-year demand sequences for each
  of 10 seeds, 36 test economics and 12 initial states, weighting each path
  by its transition probabilities. The buyers share initial conditions,
  potential labels and exogenous demand. Each still follows its own actions
  and installed capacity. A difference below 1e−11 in magnitude is treated
  as a tie. The branch-change column concerns the chosen plan, which may
  produce the same realised actions on some paths.
* **mc.csv** checks 500,000 independent paired draws against exact mean gains
  and the probabilities of financial loss and reduced work. At uniform 90%
  timeliness and nominal accuracy, the simulated gain over matched purchase
  is 30.69 millionths. The absolute error of 3.84 millionths is below one
  Monte Carlo standard error (4.24). The simulated loss rate is 1.170%.
  Exact variances give standard errors. Two-sided Bernstein bounds use a
  union bound over all 144 checks for 99% simultaneous coverage. For sample
  size n, variance v, and absolute centred bound M, the error bound is
  a + sqrt(a² + 2vL/n), where L = log(2 × 144 / 0.01) and a = ML/(3n).
  These are integration errors only, not confidence intervals for a real
  investment.
* **paths.csv** retains the first 64 nominal, 90%-timely simulation draws
  and the first 64 where lateness changes the selected branch. Matching
  paired traces are combined to 12 decimal places and their multiplicity
  recorded. Draw indices start at one. **bands.csv** gives the pointwise
  empirical quantiles and means using all 500,000 draws or all 9,957
  changed-branch draws. The initial point includes reporting charges only.
  Each subsequent year adds the discounted action cost and operating flow.
  The difference bands are based on paired differences, not subtracted
  marginal quantiles.
* **response.csv** reports the separate calibration-only response check in
  original model units. Its changed-plan frequency is relative to the
  frozen staged buyer. Service breaches count seed–setting pairs where
  any possible response covers less expected work than no purchase,
  conditional on the initial context and realised signals. The comparison
  integrates future demand and does not require each path to be protected.

