# Reproducing the network extension

This is the guide for the current paper's Figure 13 and closing discussion.
Group membership is fixed in June 2023. Folds are round-robin sets of sorted parent codes, not contiguous geographic areas. The retrospective sample requires follow-up and is not a real-time eligibility rule.
Earlier numerical labels in the research log refer to earlier drafts. Other
plots and experiments remain available, not additional claims in the paper.
The root README and research/distress/README.md cover the original benchmark,
paired policy controls, data provenance, licences and acknowledgements.

## Offline verification

From research/distress in a fresh extracted copy, with the analysis dependencies
installed, run the following. No GPU or vendor login is required for these checks.
CPU replays load frozen neural weights, not hand-selected actions.

    python verify_models.py
    python feed_projection.py --verify
    python feed_pool.py --verify
    python feed_eval.py --verify
    python feed_verify.py
    python feed_summary.py --verify
    python feed_fitted.py --verify
    python feed_latency.py --verify
    python feed_factorial.py --verify
    python feed_deletion.py --verify
    python feed_incidence.py --verify
    python network_finalize.py --verify
    python network_checks.py
    python network_readback.py
    python network_cash.py --verify
    python network_gate.py --verify
    python market_verify.py --verify
    python feed_timing.py --verify
    python feed_plot21.py

    python feed_cross.py --verify
    python feed_cross_summary.py --verify
    python feed_cross_guard.py --verify
    python feed_cross_plot.py

Figure 13: results/scarcity/feed/cross_policy.pdf. The earlier control.pdf
and report_timing.pdf files are retained as supplementary diagnostics.

## How much of the gain comes from observing capacity?

The five-seed, twelve-context US model compares masked Double Q, informed
Double Q, masked PPO and informed PPO, in that order A, B, C, D. The
information term is ((B-A)+(D-C))/2 and the learner term is ((C-A)+(D-B))/2.
Together they equal D-A exactly. Figure 13A averages returns first, then
divides the information term by D-A. The percentage is specific to this
pair of trained algorithms and their respective training budgets; it is
not the fraction of total hospital value attributable to data. Contexts
are not independent trials. cross_capacity shows paired seed-mean gaps;
cross_attribution gives the raw returns and allocation by persistence.

## How to reproduce the English purchasing comparison

From research/distress in a clean extract, after the archived feed inputs
are available, run the four feed_cross commands above. No new download,
patient records or GPU are required. The original actor weights are frozen.
Files below are in results/scarcity/feed with prefix cross_.

1. Hold the group definition, observations, training cutoff, one-month
   delivery, costs and complete-history eligibility fixed. PPO uses an
   existing actor for each report age. It is not trained for a known
   sequence of changes in age. Fitted Q uses the schedule but never future
   volumes. At each of six stages regress current and remaining capped loads
   and the next stage's fitted savings on a 15-term quadratic basis (ridge 2).
   Spot preserves the continuation value. Renting adds predicted current
   coverage times a shadow price less 0.60. Buying replaces continuation with
   predicted coverage starting next month times the price less 2.40. Select
   among eleven shadow prices (1.0 to 2.0 by 0.1) by total training cost,
   not test cost. The simple local rule buys early above one use threshold,
   otherwise rents above another, else buys spot. Select one of 432
   combinations on training cost. These approaches face the same ledger but
   have different functional forms, objectives and training procedures.
2. grid.csv: all 64 schedules for fitted Q across eight held-group folds and
   two modalities (1,024 backwards fits). ledger.csv: four schedules (0 slow,
   63 fast, 7 early, 28 later), each method, group and period. fit.csv stores
   training selections. estimates.csv gives percentage savings. A fresh report
   contains three completed months. Arithmetic uses aggregate bills and averages
   PPO seeds, never treating repeated seeds as separate providers.
3. control.csv compares the matched design with keeping each model trained
   only on one-month-old reports throughout. In both designs earlier reports
   lower point costs in both services for every method. Only the age-specific
   PPO decreases purchased capacity in the matched comparison. The decline
   disappears with a single actor. This is not an intrinsic property of PPO.
   An interval for one fixed rule includes zero. Percent changes are early
   minus later, divided by later. Intervals resample groups and paired seeds
   independently 10,000 times, retaining all dates. They describe evaluation
   variability, not retraining, multiple comparisons or the whole NHS.
4. The lower bound in ledger.csv grants perfect foresight AND joint control.
   For each group-period a mixed-integer programme chooses purchase and rent
   indicators per site-month, with rental plus cumulative purchases at most
   one. Buying does not cover the current month. Overflow above the shared
   cap incurs an extra unit charge and is minimised by a continuous slack
   variable. Re-score every solution through the physical ledger. Verify
   eight independent one-site instances against all 729 action strings
   each, two analytic limits and all evaluated controllers against the bound.
   It is not the full-information US dynamic programme, a feasible strategy,
   or a training label. The difference is not all recoverable by reporting.
5. fees.csv and breaks.csv hold early schedules and realised actions fixed.
   At rental price r the bill is C(0.60) + (r-0.60) times rental volume.
   Set the two bills equal for the crossover. A fee increase of 18.84% for
   MRI or 6.14% for CT reverses the aggregate point ranking just beyond the
   crossover. The CT crossover ranges from 0.567 to 0.680 in leave-one-group-out
   checks; do not trade on it. prices.csv reprices earlier versus later timing
   under 27 combinations of rental, purchase and spot cost (including its
   surcharge). No adjustment of actions to revised terms is assumed. These
   are stress tests of exposure rather than forecasts or recommended fees.

## When should reports arrive?

This exploratory replay uses the frozen February 2025 training cutoff, not the
April fit in the original comparison. For each modality the eight provider-group folds predict three
six-month periods starting May 2025, November 2025 and May 2026. Only histories
passing the same complete-window rules as feed_panel.py enter. Activity is not
unmet need. A "purchase" commits one monthly block of capacity until the end
of month six, not a physical scanner or a hospital's observed capex.

A standard report is a rolling three-month window ending three months before
the decision; expediting it moves its end to the previous month. At every
decision use the latest complete report already available. An expedited report
therefore also helps the next month if no new one arrives. In timing_schedules,
bit zero of mask denotes month one. We replay all 64 schedules, without
selecting the cheapest as a forecast. Months 1-3 (mask 7) versus 3-5 (mask 28)
match not just the number of reports, but the full distribution of ages:
1,1,1,2,3,3 versus 3,3,1,1,1,2 months. This comparison was motivated by
inspection of the first replay, not preregistered. It avoids an unequal
carryover opportunity in comparing months 1-3 directly with 4-6.

Age (switch): use the policy trained for the current report age. Fixed 1
(fixed) and Fixed 2 (middle_actor): always apply a policy trained with reports
one or two months old, respectively. Mismatches deliberately put a policy
outside its training conditions. No policy is trained specifically on switch
sequences. Actions after commitment are ignored and delivery takes one month.
Restart no contracts between decisions. Prices are unchanged, with no charge
for a faster report. Unit-weighted committed capacity equals sum of purchased
blocks times block size, not the number of scanners or committed test-months.

Outputs in results/scarcity/feed:
* timing_mechanism.csv: early and later totals averaged over seeds. Percentage
  change is 100 times (early / later - 1). Each 95% descriptive interval uses
  10,000 paired region and seed resamples holding dates together. Overflow
  intervals alone are absolute changes, because some draws have zero reference
  overflow. Folds share training observations and calendar shocks; intervals
  do not capture either effect, policy search, or uncertainty about prices.
* timing_agreement.csv: compare the month of first commitment including never.
  The same six seed indices are paired for each provider window. Counts are
  repeated decision paths, not new patients or independent sites.
* timing_contrasts.csv: percentage points saved on the common all-slow bill
  for that service and mode. This denominator differs from the new Figure 13 and
  the early versus later bill changes in the text. Regions and periods count
  strict improvements. timing_marginals.csv averages each expedited month's
  contribution over all insertion orders. These six allocations reconcile
  to the all-fast saving. timing_schedules.csv contains every combination.

Reconciliation: both constant-age endpoints match the existing latency ledgers
for the switch policy. The two age-matched schedules are checked independently
with a chronological state machine for every group, period and seed. Each bill
is 0.6 times rented plus 2.4 times committed volume, plus spot volume and its
overflow surcharge. Both actors use the same fresh weights in the early block;
identical early purchases are not independent replication. What changes is the
late comparator: MRI committed volumes of 64,151 (age-specific) versus 34,299
(fixed one-month policy) converge to 44,902 when reports move earlier. The
different late decisions explain the opposite signs. The six-month horizon
can magnify early information value. The data cannot establish that faster
reporting will reduce clinical waiting times or real-world capital spending.

## What the evidence can resolve

The hospital study estimates descriptive associations; the decision experiments
test what a policy can do inside a specified model. The purchasing task uses
historical NHS activity with artificial prices and supply. The separate investment
problem uses integer optimisation, not a reinforcement-learning agent, to identify
the maximum value compatible with specified approval rights and funding.
They test related mechanisms on different scales; NHS records do **not**
identify US financing behaviour, a merger effect or stock returns.

### Out-of-region diagnostic tests

NHS England DM01, reported provider-level data, July 2022 to October 2026.
Use results/scarcity/modalities.csv with original dated hashes in
results/diagnostics/sources.csv. For source retrieval see scarcity_source.py and
the research README. Monthly counts are test activity, not distinct patients,
scanner-level capacity, reimbursements or all demand. Geography is a simulated
purchasing pool using June 2023 parent labels. It is not a map of ownership.

1. Use 12 prior months, requiring positive counts, a first-nine-month mean
   of at least 100, a June 2023 mapping, complete evaluation records and
   at least two eligible providers in a group. Follow-up zeros are allowed.
   audit.csv reports attrition. Missing future records can still select the sample.
2. Split sorted parent codes into eight folds. Hold every provider in a fold
   outside its own training. Fit with rolling origins July 2023 to November
   2024, through April 2025. Evaluate only May and November 2025 and May 2026,
   each for six months. The evaluated 34 groups include 129 distinct provider
   codes, 378 MRI and 376 CT histories; summed activity is 6,440,597 and
   12,555,723, respectively. Services and time series have been seen in earlier
   research; this is not a new external population.
3. A capacity unit is 10% of the first nine months' mean. Demand is excess
   over that mean, floored at zero. The policy may use spot, rent one month
   for 0.6, or buy coverage through month six for 2.4. While awaiting delivery
   it uses spot. Spot costs 1, then 2 after group supply is exhausted. The
   5%, 10%, 15% caps are relative to summed baseline volume; in code they
   are 0.5, 1, 1.5 in units of incremental capacity. All activity is served.
4. The policy sees time, the last and three-month mean clipped use, group
   average, relative size and cap. Compare t-1 versus t-3 reporting, or
   change in the queue relative to its own historical mean, scaled by the same
   activity unit. This assumes access to internal data, not contemporaneous
   availability of the revised public files. Follow-up: limit every training
   outcome to February 2025, consider reports ending at t-1, t-2, t-3.
5. Each batch fits three observations x six paired seeds, varying network
   initialisation and action draws. Actor and critic each have one 32-unit tanh
   layer. Optimisation uses clipped ratios [0.8,1.2], three passes per update,
   3,600 updates and a tapered entropy coefficient. The reward is the site's
   marginal cost relief holding peers' actions constant. The endpoint is the
   aggregate group bill. No realised clinical outcome enters the reward.
6. Reconstruct each bill using two ledgers. Refit 432 purchasing heuristics
   per observation and select minimum aggregate training cost at each cap;
   these vary purchase, rental and time cutoffs. A separate fitted Q control
   uses backward ridge fits of current use, remaining covered use and
   continuation value. Select among 11 marginal cost assumptions from 1 to 2
   using full training group costs. Reprice frozen decisions over 27 triples
   without claiming optimality at new prices. Savings are 100*(1-new/base)
   on summed costs averaged across seeds. Regions and paired seeds are
   resampled independently with replacement 10,000 times. Dates are kept
   intact within region. These descriptive intervals omit training-sample
   uncertainty, repeated use of the panel and common calendar shocks.
7. Projection task: separate linear fits use the last three observations
   divided by baseline to predict average activity or average six-week-plus
   waiting stock in the following six months. Negative predictions are set to
   zero. Errors sum absolute deviations divided by total actual counts.
   The pooling bound matches positive and negative deviations across regions
   in each month. At most min(total excess, available fraction * total shortfall)
   can be matched. A fall in activity need not free any equipment or staff.
   The rotation experiment preserves within-block marginal counts and breaks
   calendar alignment. It is not an estimated alternative health system.

To retrain use a fresh copy and an empty checkpoint destination (feed_train.py
skips completed batches). Keep the three input panels in results/scarcity.
Run feed_panel.py, feed_train.py, then feed_train.py --latency using CUDA PyTorch
(recorded per run), then the feed scripts above without --verify. Hardware,
library and CUDA reductions can alter learned weights. Never mix checkpoints.

### Capital programme

* Scale reference only: Lumexa 2025 annual report PDF pp. 16 and 18,
  https://www.sec.gov/Archives/edgar/data/2071288/000119312526187335/d318733dars.pdf .
  The company reports USD 4m initial investment on average, and targets annual
  adjusted EBITDA of USD 1m to 3m per centre. All other financing terms,
  schedules, shock probabilities, simulated returns and decision rights are
  illustrative, not company guidance. See also RadNet 2025 10-K on investment
  requirements: https://www.sec.gov/Archives/edgar/data/790526/000162828026013337/rdnt-20251231.htm .
* Use one calendar per site, amounts in USD millions. On signing, pay 4.
  Pay 0.025 per pre-opening month through opening (six or twelve months).
  In operating month j from 1 to 12 cash is -0.4*(12-j)/144. Then cash
  increases to 2*0.60/12 per month by operating month 24. Stop at 120 months
  after signing; discount from programme inception at 12% effective annually.
  The alternative common end date gives later sites less time to contribute.
  No residual, acquisition premium, interest charges or deal fees are added.
  NPV here is an opportunity comparison, not a levered equity return.
* Minimise neither demand nor the number built: all 100 must be signed by
  month 24. Four equal regions initially sign equal counts. Each first wave
  is entirely late with probability 0.2. Follow-on marginal risk is 0.2,
  regardless of the first wave. For each time and order, take the smaller
  cumulative cash path across the two timings; require the cash balance plus
  the funding line to remain non-negative in every month. Local budgets restrict
  movement between divisions. The pooled alternative shares one line.
* network_budget.py and network_gate.py take 80 starts as given; failure there
  means no schedule for the final tranche fits that particular mandate. It is
  NOT default. network_replan.py relaxes the opening count. network_approval.py
  also allows unconditional pre-authorisations until the review. Before review,
  commitments cannot depend on the observed late count. Afterwards a schedule
  may depend on that count but not on future outcomes. Staging the initial
  order is therefore an alternative to obtaining new finance. The paper uses
  pre-authorisation, the same ten-year life and 436 total funding. The 100-site
  design is not necessarily representative of a real operator's pipeline.
* NETWORK_STRESS.md defines the joint parameter study. The common-shock weight
  mixes a binomial distribution over late regions with a shared all-or-none
  shock, preserving marginal probability. Equal-probability Sobol coverage
  is not a probability law for real projects. The mandate in NETWORK_TRIGGER.md
  pools states 0/1 and 2/3/4, constraining every post-review month to be
  identical within each set. The guard additionally enforces the opposite
  branch for counts one and two; it protects liquidity, not realised profit.
  Reporting-error stress does not model how often errors occur.
* For full regeneration in a scratch copy, run network_budget.py, network_gate.py,
  network_replan.py, network_approval.py --full, network_rebuild.py then
  network_finalize.py --rebuilt. Start with an empty results/network/direct
  directory. The main full pass explicitly disables solver presolve and now
  checkpoints every economic configuration. The initial pass with default
  preprocessing is archived alongside it in results/network/audit. The
  two solver configurations disagreed by over USD 1,000 on at least one
  objective in 12 of 1,024 cases. The first and second passes each gave
  176 reversals among 310 cases with a substantial initial gain.
  For each individual optimisation (not the difference between policies)
  network_finalize.py retains the highest feasible value and the larger
  solver-reported upper bound. A reported bound is not a proof of global
  optimality. Strict rankings require a gap exceeding USD 1,000 after
  these bounds. Dropping all 12 disputed settings leaves 174 reversals
  out of 303 (solver_sensitivity.csv). No conclusion rests on the last
  digit of a specific optimum. network_checks.py independently rebuilds
  cash flows, state probabilities, peak funding and present values for
  the base, binary and protected mandates. Offline replays read frozen
  CSVs; repeat integer solves can change tied schedules and solver gaps.

### How Table 9 allocates savings

Let R and P denote the aggregate bills under a training-selected rule and
PPO; subscripts o and n denote older and newer reports. Average the two
possible orders of making the changes. The feed contribution in points is
50*((Ro-Rn)+(Po-Pn))/Ro. The policy contribution is
50*((Ro-Po)+(Rn-Pn))/Ro. They add exactly to 100*(1-Pn/Ro).
For MRI the rule-only reduction is 4.29 points versus 1.00 for PPO
alone. The joint reduction is 6.46 points, so 1.17 points are interaction,
split equally by this convention. The 5.52% PPO-to-PPO comparison uses Po
as its denominator and is NOT a component to add. Regional comparisons
first average each policy across seeds and add the three windows.
The median group and total network effects need not have the same sign.
An accounting transfer covering every loss would consume gross losses
divided by gross savings; that is not extra economic cost. All redistribution
and factorial decompositions are exploratory. Contract and outcome units
are simulated; no counts are actual pounds saved or clinical outcomes.

The earlier-cutoff check in latency_summary.csv uses 16 additional CUDA batches.
With the final two training months removed, access to t-1 rather than t-3
reduces the simulated MRI bill by 6.04% (4.32 to 7.87%) and CT by 2.39%
(0.36 to 4.41%). The final one-month change alone is uncertain for CT.
This is a nested sensitivity, not a statistically independent replication.
An independent implementation in feed_verify.py checks 2,828 bills starting
from the source panel and model weights. It uses no feed feature or ledger
function. An agreement check cannot validate the economic assumptions.

The final influence audit in feed_deletion.py removes one to four of
eight provider-group folds, one complete evaluation period and one paired seed.
For each of the 144 single-fold deletions the data effect exceeds the
policy effect in MRI; for CT that holds in 132. With four folds omitted
the comparison is positive in 1,257/1,260 for MRI and 998/1,260 for CT.
These subsets overlap. This checks concentration, not independent validation
or statistical significance. No policies were re-fitted. Column indices
are zero-based; periods and seeds are in ascending order.

### Test of financial prediction

network_cash.py uses annual observations from the two SEC YTD ledgers, not prices.
Current margin = 100*(operating cash flow - cash capex)/sales. For each target
firm and origin 2017-24, fit other firms' next annual change on the previous
change, or separately on changes in operating cash and negative capex ratios,
using only targets publicly filed before the current filing. The baseline holds
the margin unchanged. Year-to-year cash collection, disposals, accounting
changes, total versus continuing operations and acquisition timing are possible
confounders; the numerator is not distributable cash. An alternative same-tag
sensitivity is reported. The reported 14 firms use the hospitals, provider
services and replication-care baskets. The other groups are not a random sample.
Tagged SEC facts can include inappropriate components: network_audit.py is an
optional raw-cache check. The annual analysis replaces the generic 2012 RDNT
component with reported net service revenue of 647.153m from
https://www.sec.gov/Archives/edgar/data/790526/000101968713000862/radnet_10k-123112.htm .
The first usable original RDNT trading feature is from 2016 and did not use it.
See the earlier market section for trading assumptions and the negative full
sample result. Do not infer that all capex reductions represent deferred maintenance.

The project question and financial emphasis were directed by the author.
OpenAI ChatGPT/Codex and Zero assisted with design, programming, execution,
interpretation, drafting and checking. No partner organisation supplied these
simulated investment terms. No individual patient records are included.
