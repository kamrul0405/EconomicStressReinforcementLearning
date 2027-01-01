# What does the buyer still own at month six?

An imaging provider can lower this year's purchase bill by renting more often. If a rival has already secured the slots needed next quarter, that comparison misses an asset. In this simulation, the timing advantage depends on what survives the contract date.

## Frozen orders

The original orders stand. A commitment buys a site a monthly block equal to 10% of baseline activity, available next month through month six. We test what those orders would be worth if every purchased block also remained usable at no further charge for up to six months. Rentals still expire monthly. This is not an assumption about actual NHS contracts.

For each provider-month after expiry, count **at most the block size** and **only recorded tests above that provider's original baseline**. Multiply by 0.60 per slot used (the monthly rental rate) and subtract this illustrative value from the original bill. For instance, if a site normally performs 1,000 tests and next month's activity is 1,030, a block of 100 earns a credit of 18, not 60. We never credit the same slot twice within a month. There is no residual value for idle capacity. The price is a proxy, not the exact cost of replacing a partially used block, observed cash flow or a patient benefit.

Compare the same 66 complete group-windows for each service. Of 34 groups at each of the May and November 2025 starts, 33 at each start have complete follow-up for every original member. This gives 34 distinct groups. No group starting in May 2026 has six months of follow-up by October 2026. We do not impute the missing months. The scenarios overlap in calendar time and cannot be added into a running budget.

**Advantage of reports accelerated in months 1–3 versus months 3–5**, as a percentage of the original later schedule's six-month excess-work bill. Positive means earlier is better. These are changes in value, not changes to the cash paid.

| Service and method | No carry | Three more months | Six more months |
|:---|---:|---:|---:|
| MRI, proximal policy optimisation (PPO) | 4.82% | 0.27% | −4.68% |
| MRI, fitted Q | 2.40% | 6.97% | 12.68% |
| MRI, threshold | 3.74% | 5.70% | 7.89% |
| CT, PPO | 3.46% | 0.33% | −3.21% |
| CT, fitted Q | 4.27% | 7.28% | 10.61% |
| CT, threshold | 3.50% | 3.94% | 4.62% |

The early PPO policy committed to fewer slots. As the rights last longer, the later policy has more capacity available to meet subsequent workload. Fitted Q moved in the opposite direction. Across the full original three windows, a uniform residual value of just 0.324 per purchased slot would eliminate early PPO's 0.79% lead over early fitted Q for MRI: 3,225.26 less spent divided by 9,955.97 fewer slots secured. That flat credit is a separate calculation, not the follow-up test.

For the matched MRI sample, the PPO difference after three extra months is 0.27% (paired 95% resampling interval −3.07% to 3.93%). At six months it is −4.68% (−9.10% to −0.15%). Each starting date separately has a negative point estimate at six months but an interval that includes zero. Updating baseline to the nine months before expiry also weakens that result (−3.27%, −6.50% to 0.02%). The conclusion is sensitivity to contract duration, not proof that delayed reporting helps. Earlier reports do not change the historical activity we replay.

## Could an agent learn to allow for the extra months?

We refit the quadratic fitted-Q control, once ignoring and once anticipating the credit. We hold training histories, reporting schedules, test groups, price grid and evaluation credit fixed within each comparison. Both learners train on starts from July 2023 through March 2024; the last follow-up ends in February 2025. The shorter training window means these fits are not the same as those above. The action to commit now adds predicted post-expiry use valued at 0.60 per slot, capped at the block size each month. This enters the backward recursion, so waiting can also become more valuable. The group cost used for selecting the shadow price includes that credit. Held-out activity after expiry is used solely for scoring.

With three extra months, the adapted early-report MRI learner secured 61% more capacity, but its value **fell** by 3.02% of the unadapted learner's original bill (95% interval for the gain −7.11% to 0.76%). The corresponding CT gain was 3.09% (−0.07% to 6.41%). With six extra months, the gains were 4.69% and 10.65%, respectively. At six months, fully used extra slots can earn more credit than the original commitment price. That generous assumption makes additional purchases attractive by construction. It is a stress test rather than a recommendation.

A procurement team should verify expiry dates, the cost of keeping staff available and whether contracted slots can actually be used before treating a lower current bill as a permanent saving. Recorded tests are throughput, not unconstrained demand. Baseline and unit-price sensitivities are in the tables. The exercise cannot infer actual waiting-list outcomes, tariffs, earnings or share returns.

## Replay

Run from the directory containing this note with the archived panel, policies and cross-checks. No new training of PPO or external downloads are required.

    python network_risk.py --verify
    python network_risk_train.py --verify

Omit the flag to regenerate the five tables in results/network_risk. The first script matches 3,232 original bills and commitment quantities against cross_ledger.csv and checks pooled totals against each start. The second checks the zero-credit actions against the original backward recursion. Both resample whole groups 10,000 times, retaining dates; the first also resamples the six paired PPO seeds together across groups when relevant. Intervals condition on historical months and learned fits, not future shocks or all exploratory comparisons.

* coverage.csv: original and fully observed group-window counts.
* credit.csv: flat-credit crossovers on the original three windows. Negative values imply no reversal for a nonnegative credit.
* sensitivity.csv: matched contrasts. The schedule codes 7 and 28 denote months 1–3 and 3–5. Baseline “use” holds original activity fixed; “reset” updates it at expiry. The price of 1 is the ordinary spot rate. Comparisons with a different method use that method's unadjusted bill as denominator.
* refit.csv and refit_group.csv: adapted versus unadapted orders, group results and normalisation. They compare models under the same post-period rights, not the price of purchasing those rights.

Source: NHS England, [Diagnostic Waiting Times and Activity, DM01](https://www.england.nhs.uk/statistics/statistical-work-areas/diagnostics-waiting-times-and-activity/monthly-diagnostics-waiting-times-and-activity/), as archived in the study panel. Monthly reports here represent hypothetical internal information sets, not proof that a published return was available in real time. The two plan files record the exploratory sequence.
