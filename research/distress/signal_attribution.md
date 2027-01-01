# Where the savings came from

At a fee of 0.00025 per report, the sequential buyer spent 40% less on reports than a buyer who always ordered both. **The two buyers made exactly the same investments.** Against a buyer who could choose a package in advance, however, almost 76% of the net gain came from a single change in the investment decision. The distinction matters because that change also reduced the amount of work served.

This is an exploratory replay of the [sequential report experiment](sequential_reports.md), not a fresh validation sample. The construction quote and demand persistence are known. Both reports, if bought, describe conditions at the time of commitment (age zero). Occupancy at hospital B is measured without error; the staffing report has 80% sensitivity and specificity. Staffing remains stable. The audit reuses the ten frozen PPO controller pairs, their calibrated purchase policies and all 36 test settings. All cash amounts are discounted model units. Service is discounted work served divided by discounted displaced demand, not the number of patients treated.

## Three comparisons

| Sequential buyer relative to | Gross gain | Fees saved | Net gain | Service change (percentage points) |
|---|---:|---:|---:|---:|
| Always order both | 0 | +0.000200 | +0.000200 | 0 |
| Choose a fixed package in advance | +0.000228 | +0.000072 | +0.000300 | −0.103 |
| Order neither | +0.000583 | −0.000300 | +0.000283 | +0.458 |

**Against both.** The sequential and both-report rules choose the same first action *and continuation* in all 360 entries of the decision table: ten seeds, three quotes, three persistence values and four possible label pairs. The identical gross returns and service follow from this agreement. Of the 90 initial choices, 18 avoid both reports and 72 start with occupancy. In those 72, only one occupancy result warrants a staffing report: low occupancy in 62 choices and high occupancy in ten. The two occupancy labels are equally likely. Skipping both saves 0.4 reports per decision on average; stopping after occupancy saves another 0.4. Each accounts for half of the 40% reduction from two reports to 1.2. This is an identity for these policies, fees and weights, not a general law about report order.

**Against the fixed package.** The buyer choosing upfront can decline both reports and can condition its choice on the quote and persistence. That buyer chooses neither 18 times, both 62 times and staffing alone ten times. The sequential rule makes a different investment only at a quote of 0.09 with independent annual demand draws (ρ = 0). This is one of the nine quote–persistence combinations. The fixed buyer learns only that staffing is low and expands B. The sequential buyer sees low occupancy at B and waits without ordering the staffing report. The decisions differ when both potential labels are low. The unused staffing label is visible to the evaluator, never to the sequential buyer.

These ten differing decision-table entries, one per seed, account for all of the gross gain. Averaging over seeds and persistence, the sequential buyer beats the fixed package in 33 of 36 settings, but **24 wins come entirely from lower fees**. Without the middle quote the mean gain is 0.0000917, all fees. The three net losses occur at a quote of 0.09:

| Usable share of spare capacity | Emergency cost | Net change | Service change (percentage points) |
|---:|---:|---:|---:|
| 2.5% | 0.37 | −0.003891 | −0.657 |
| 2.5% | 0.49 | −0.008682 | −0.657 |
| 8.5% | 0.49 | −0.000875 | −0.407 |

**Against neither.** The sequential buyer earns more on average and serves a greater proportion of demand. Unlike the fixed-package comparison, this is the benchmark against which service was screened on the calibration grid. It does not ensure that the buyer preserves the service attained by another package.

## The cost of waiting

Across the full grid the sequential buyer spends 0.002500 less on capacity than the fixed buyer. Higher emergency costs consume 0.002109 of the saving. The network forgoes 0.000296 in contributions on work not served and saves 0.000133 in transfer costs. The remaining 0.000228, plus 0.000072 in lower report fees, is the net advantage of 0.000300. With fees waived and both policies unchanged, only the gross component remains.

Service falls in nine of the 36 settings, is unchanged in 27 and improves in none relative to the fixed package. To test how much that matters, suppose the network incurs an **additional** cost λ for each unserved unit, beyond lost contribution. The net difference becomes

    0.000300351 − λ × 0.001477990.

Here 0.001477990 is the mean difference in discounted work served, not a percentage. The advantage vanishes at λ = 0.203216. At 0.20, equal in magnitude to the model's regular contribution per unit, only 0.00000475 remains. At 0.34 the comparison favours the fixed package by 0.000202. These are illustrative penalties applied to unchanged decisions, not estimates of harm, actual reimbursement rates or a re-optimised policy.

## Placebo labels

Replace either or both signals with independent fair coins. Both buyers still act as if the reports have their original accuracy. The evaluator sums over all possible labels exactly, so the estimates contain no coin-toss sampling noise.

| Reports at commitment | Net gain vs fixed | Net gain vs neither |
|---|---:|---:|
| Original signals | +0.000300 | +0.000283 |
| Random occupancy only | +0.000080 | −0.000754 |
| Random staffing only | +0.000857 | −0.000998 |
| Both random | +0.000494 | −0.001781 |

Even two uninformative reports beat a fixed buyer who also trusts those reports. Both buyers lose to purchasing neither. A favourable comparison with a misinformed alternative cannot establish that the information itself has value. We keep the purchase rules frozen to isolate reliance on the labels; a buyer told in advance that the signals were random could decline them. Randomising occupancy can also send the controller to a branch screened for the wrong occupancy profile.

## Reproduction

From `research/distress`, run `python signal_attribution.py --verify`. Omit `--verify` to regenerate these four tables. No network, GPU or new training is needed. The replay checks all 1,440 nominal seed–setting–rule rows against the original gross returns, fees, net returns and service fractions. It reconstructs transfers from the regular workload above local demand, checks the economic identity and verifies that results not purchased cannot affect the choice. The 360 decision-table entries and the 360 seed–setting pairs have different meanings. Neither is a sample of independent hospitals.

- [Switches](results/signal_attribution/switches.csv): potential labels, orders, branch IDs and first actions. A label of zero means low; one means high.
- [Settings](results/signal_attribution/settings.csv): equal-weight means by construction quote, usable capacity and emergency cost, pooling discounted service and demand before dividing.
- [Quote and persistence](results/signal_attribution/quote_persistence.csv): diagnostic that isolates the one investment change.
- [Sensitivity](results/signal_attribution/sensitivity.csv): signed cash components, fees, placebo labels and additional service penalties. Differences are sequential minus comparator. A blank shadow threshold means there is no unique positive crossover.
