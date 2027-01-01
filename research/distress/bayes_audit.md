# What an 80% staffing report leaves out

A buyer deciding whether to expand a hospital needs to know how often supposedly usable
beds can actually be staffed. A report that overstates spare capacity and one that misses it
can both be correct eight times in ten. In this model the difference changes which report
the buyer orders first.

All verification records below are **hypothetical**. The calculations use the two-site
simulation, not measured staffing errors, clinical outcomes or hospital returns. Values
are normalised net present value (NPV), net of report fees but before the cost of collecting
reference checks. Each report costs 0.00025 in the main comparison. Both reports arrive
before the decision. [Design and sensitivity grid](bayes_audit_protocol.md).

## An example with the same number of correct reports

Suppose the reference set contains five cases with low usable capacity and five with high
capacity. The three rows exhaust the ways to classify eight correctly. Estimate each class
separately with a Beta(0.5, 0.5) prior. All three rows then have 75% posterior predictive
balanced accuracy. High means at least 10% of nominal spare capacity is usable.

| Errors in ten checks | P(truly high given a high report) | Staffing ordered | Staffing first | NPV vs neither | NPV vs best fixed |
|---|---:|---:|---:|---:|---:|
| Two false highs | 68.75% | 11.67% | 0 of 90 | −0.000124 | −0.000323 |
| One of each | 75.00% | 28.89% | 0 of 90 | +0.000187 | −0.000015 |
| Two false lows | 87.50% | 73.33% | 61 of 90 | +0.000296 | +0.000127 |

These are sequential buyers using proximal policy optimisation (PPO) continuations on the
stress grid. Each of 10 paired seeds contributes three quotes and three persistence levels:
90 equally weighted public decision cells, **not 90 independent hospitals**. “Staffing ordered”
includes second orders, averaged over potential report results. “Staffing first” counts public
cells, including those in which no report is bought. The fixed comparator chooses among
neither report, either alone, or both before observing a result. It can condition on quote
and persistence and is recalibrated for each row. Both comparators can choose first actions
and continuations from the same library.

The dynamic programming (DP) continuation check also switches towards staffing first
(1, 0 and 5 of 9 cells), but its NPV relative to neither stays positive (+0.000419,
+0.000156 and +0.000343). Error direction matters for the order. The financial sign
reversal depends on the controller. Nor is fitting separate error rates uniformly better
out of calibration: relative to using a pooled 75% rate under the **same** error process,
the sequential PPO buyer changes NPV by −0.000247, 0 and +0.000044 respectively.

### Follow one decision

Take the first paired seed (21), the lowest build quote (0.045) and zero persistence.

- **Two false highs:** buy neither report and expand B.
- **One error each way:** order B's occupancy. If it is high, expand B. If it is low, check
  staffing and expand A only when the staffing report is high.
- **Two false lows:** check staffing first. If it is low, expand B. If it is high, check B's
  occupancy and expand A only when that occupancy is low.

The last two rows use the same action map. With two false lows, a high staffing report
occurs with probability one third. Low B occupancy occurs with probability one half.
Checking staffing first therefore takes 1⅓ reports on average rather than 1½. It saves
one sixth of a fee, or 0.0000417, without changing the operating plan. With one error
each way both orders cost the same. In the original symmetric 80% illustration, too,
occupancy first is a tie-break: in all 72 active PPO and seven active DP cells either
order gives identical operating plans and expected fees. This equivalence requires
timely reports, equal prices and the assumed label frequencies.

For specificity t and sensitivity s, with equally likely true classes, a high label has
probability (s + 1 − t)/2 and its positive predictive value is s/(s + 1 − t). The same
interpretation does not transfer mechanically to a different class mix.

## How many checks support the quoted accuracy?

Assume instead a **common** sensitivity and specificity q. Under a Beta(a,b) prior and
k correct labels in n independent checks, the posterior is Beta(a+k, b+n−k). For one
possible staffing report, the expected payoff of any fixed strategy is affine in q.
The risk-neutral rule therefore uses the posterior mean (a+k)/(a+b+n). Two posteriors
with the same mean produce the same current decision, even if one is more uncertain.
The full distribution matters if the buyer can verify again before purchasing.

| Correct | Mean q, uniform prior | Staffing ordered | NPV vs neither | NPV vs best fixed | NPV vs frozen 80% sequential |
|---|---:|---:|---:|---:|---:|
| 4 of 5 | 71.43% | 6.11% | −0.000066 | +0.000015 | +0.000017 |
| 8 of 10 | 75.00% | 28.89% | +0.000187 | −0.000015 | +0.000118 |
| 40 of 50 | 78.85% | 40.00% | +0.000234 | +0.000100 | 0 |
| 80 of 100 | 79.41% | 40.00% | +0.000258 | +0.000100 | 0 |

Each row scores both rules at that row's predictive rate. The last column isolates a
change in the rule; changes across rows also reflect different reliability assumptions.
With 8/10 correct, Beta(9,3) gives a 95% equal-tail interval of 48.2% to 94.0% for q.
The calibrated sequential rule changes the purchase plan in 20 of 90 PPO cells relative
to the frozen 80% rule. On the stress grid neither earns 0.048453, always buying both
earns 0.048323, the best fixed buyer earns 0.048656, and sequential earns 0.048641.
The original 80% sequential rule earns 0.048523 when evaluated at 75%. Recalibration
therefore helps the sequential buyer while helping its fixed competitor even more.

This is sensitive to the prior. At 8/10, the cautious Beta(3,3) prior gives 68.75%
predictive accuracy and a sequential gain of −0.000068 vs neither. Beta(0.5,0.5)
gives 77.27% and +0.000166. Beta(4,1) keeps accuracy at 80% and gives +0.000283.
These are design assumptions, not empirical confidence limits.

## The price of further verification

Write A = a+k and B = b+n−k. For m further checks, enumerate every count x from 0 to m
with probability choose(m,x) × Beta(A+x,B+m−x)/Beta(A,B), where Beta denotes the beta
function. For each x, choose again at qₓ = (A+x)/(A+B+m). Evaluate the new and unchanged
plans at the same qₓ, subtract, and average using those probabilities.

For the primary 8/10 uniform-prior case, **20 more checks** change the contingent purchase
plan in an expected 34.57% of public PPO cells. They are worth at most 0.000206 in total
for one decision under the calibration model. That value is **not** a per-check price.
On the stress grid, applying the updated rule instead changes NPV by −0.000044 before
verification costs. DP gives +0.000258 in calibration and +0.000078 on the stress grid.

| Additional checks | PPO calibration value | PPO stress-grid change |
|---:|---:|---:|
| 1 | +0.000048 | −0.000090 |
| 5 | +0.000122 | −0.000108 |
| 20 | +0.000206 | −0.000044 |
| 50 | +0.000244 | −0.000013 |

An optimal buyer can always ignore extra information under the calibration model. Negative
transfer means the updated policy is being assessed under different economics. It does
**not** establish that checking less is generally better. In practice, check both the
vendor's mistakes and the cost of acting on them locally.

## Reproduce offline

From `research/distress`, with the project dependencies and frozen inputs present:

```text
python bayes_audit.py --verify
```

The command rebuilds all calculations in memory and compares them with the saved files.
Run `python bayes_audit.py` without the flag only to regenerate the tables. No network,
GPU or fitting step is required. Keep the Python modules in this directory, the original
`results/calibration.csv` and the frozen policy archives in `results/audit_value`,
`results/advance` and `results/robustness25`. The code rebuilds the nominal buyer from
`sequential_reports.py` and `staff_value.py`. It checks branch choices, the service screen,
whether hidden labels can change an action, both orderings at equal fees, the worked example,
the beta-binomial probability and predictive-mean identities and the non-negative calibration
value of extra checks. A separate enumeration of individual latent states reproduces the
directional decisions and scores with the original menu and evaluator.

- [comparison.csv](results/bayes_audit/comparison.csv): 5,760 rows. Four priors, five records,
  nine fee combinations, both economics grids, PPO and DP, two decision rules and four buyers.
  The zero-check reference uses an assumed 80%, not an observed fraction. Columns net_q60,
  net_q80 and net_q100 hold decisions fixed while varying true accuracy.
- [verification.csv](results/bayes_audit/verification.csv): 1,280 exact pre-posterior comparisons.
  A plan change means the purchased set differs for at least one possible label pair, not
  necessarily that a different report is ultimately purchased.
- [outcomes.csv](results/bayes_audit/outcomes.csv): 336 rows covering every possible number
  of correct additional checks for the primary 20-check design.
- [direction.csv](results/bayes_audit/direction.csv): 144 rows. Modes separate, pooled and
  plug80 choose at the two class rates, common 75% and common 80% respectively. Every rule
  in a given error scenario is scored at the same two class rates.
- [strategies.csv](results/bayes_audit/strategies.csv): 3,564 public-state plans at equal prices.
  Suffixes are the potential B occupancy and staffing labels, low = 0 and high = 1. Columns
  buy_B and buy_S state which results are actually available. Action plans 2 and 3 in the
  example expand A and B respectively, then follow the delayed-report continuation.

The 36 stress settings reuse the staffing experiment's test economics: four usable fractions
and three emergency costs crossed with three observed quotes. Calibration uses two different
usable fractions and two different emergency costs with the same quotes. Neither policy
selection nor the service screen sees stress outcomes. Screening preserves expected discounted
workload in each compatible calibration context relative to the flexible no-report buyer.
There is no guarantee for individual patients, realised demand paths or other environments.
The model assumes stable staffing, exchangeable checks, error-free reference labels and
immediate reporting. The stress grid has been studied previously and is not a new validation
sample. None of these results estimates a real vendor's reliability or a financial return.
