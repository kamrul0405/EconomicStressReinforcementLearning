# Does annual staffing tell us which spare beds can be used?

Annual occupancy is a ratio of recorded bed-days used to recorded bed-days available. It does not say how many specialist teams are available next week, whether operated beds can be expanded, or where new patients will go. This is an empirical falsification, separate from the two-site reinforcement-learning experiment.

## Design

We use the same 14 SHA256-locked CMS Hospital Provider Cost Report annual extracts for 2011–24. Retain short-term (STH) and critical-access (CAH) hospitals with provider type 1, fiscal years of 330–400 days, positive beds, available days and discharges, net patient revenue over $1m, occupancy 0–1.10 and net income from service to patients between −100% and +100% of net patient revenue. Select at most one report per institution/year by distance to 365 days and latest end date. Link three contiguous fiscal reports on provider CCN, state and facility type; require consecutive fiscal-year end years and adjacent dates (no gap or overlap). Excluded records and unmatched follow-up are not presumed failures or closures.

The main analysis fixes the development set at target fiscal years through 2020 and the holdout at target fiscal years 2023–24. Training outcomes end before the first holdout baseline begins. FY2021–22 outcomes are neither train nor test. This is a calendar holdout on revised cost reports, not a database of first-published filings. It does not prove a specific predictor was obtainable by a certain trade date; economic forecasts could differ in real time.

The primary decision is whether annualised discharges increase by more than 5% in the next fiscal report. Secondary: among those **observed** to increase more than 5%, identify declines in patient-service margin greater than 1 percentage point. The secondary test uses realised growth solely for defining its scenario cohort, not as an input; it is not a prospective screen that can identify all future margin losers.

Regularised logistic regressions share the same training/test cohort, fixed C=1, median imputation and missingness indicators fitted only in development, and training-fitted scaling. Compare:

* History: facility type, log annualised discharge volume and beds, prior changes in their logs, current patient-service margin, outpatient fraction of gross inpatient plus outpatient charges.
* Capacity: history plus occupancy, its square and prior change.
* Staff only: replace occupancy features with staffing features.
* Staff: capacity plus log payroll employees (full-time equivalents) per reported bed and its year-to-year change.
* Expanded: staff plus direct patient care contract labour spending divided by that spending plus Worksheet A payroll salaries, and the change in this fraction.

Staff density outside 0.1–200 FTE per bed is treated as missing. Nonpositive payroll or invalid fractions are also missing, not zero. Payroll FTE is hospital-wide (including nonbedside functions); staffing density may be high because more outpatient work is performed. Contract labour expense combines prices and quantities, not people or clinical hours. Neither variable measures reserve nurses, theatres, scanner time, local referrals or queue capacity.

Brier error is mean squared error of predicted probability against binary outcomes (lower is better). The gain is the capacity model's Brier less that of another model on the *same* test rows. Paired 95% intervals resample 10,000 times by state/territory, retaining hospitals and both dates. This quantifies geographic variation for fixed trained models and time periods, not future economic cycles; regression residuals may still be dependent across states. Test years are reported separately to expose time effects.

After viewing the main holdout, we additionally compared against a simple training-period event frequency by facility type and reran all models on the subset with complete payroll and contract features (current and prior). These are explicitly post-result diagnostics, not newly independent tests. No model is chosen based on their outcomes.

## Results

| Historical model | Discharge growth Brier (8,102 transitions) | Margin decline among realised growers Brier (2,713 transitions) |
| --- | ---: | ---: |
| Facility-type frequency | 0.23984 | 0.20841 |
| History | 0.24206 | 0.20689 |
| Capacity | 0.24130 | 0.20744 |
| Staff without occupancy | 0.24171 | 0.20680 |
| Staff plus occupancy | 0.24142 | 0.20687 |
| Expanded (with contract spending) | 0.24667 | 0.20387 |

The 8,102 transitions cover 4,174 institutions and 53 states/territories. Of these, 2,713 transitions at 2,239 institutions had discharges grow more than 5%; 29.1% nevertheless lost more than one point of patient-service margin. This is a cohort with three contiguous years, not the earlier two-year growth-conversion sample.

Adding payroll staffing to the capacity model increases growth Brier by 0.00012 (paired gain interval −0.00040 to +0.00016). Expanded features are worse still (gain −0.00537 [−0.00650, −0.00429]). No primary growth model outperforms the simple frequency baseline by point estimate. The staff model's growth ROC AUC is 0.482. Annual historical records offer no useful growth ranking here.

Within observed growers, the payroll gain is 0.00056 [−0.00081, +0.00184]; including contract expense gives 0.00357 [−0.00065, +0.00796]. The expanded model's gain is negative in FY2023 (−0.00341) and positive in FY2024 (+0.00885). Among 1,652 growers with all contract inputs reported, its improvement is 0.00126 [−0.00664, +0.00897]. Missingness matters: 58.3% of growth-test records have both contract fractions, compared with 99.6% having both payroll staffing levels. The complete-payroll sensitivity gives the same qualitative null.

One secondary contrast is instructive: among 530 growers starting at occupancy >=75%, payroll features reduce Brier by 0.00294 [0.00063, 0.00556] compared with the capacity model. However the simple frequency model (0.21055) still beats the staff model (0.21149) by point estimate and the complete-contract subgroup's staffing gain interval includes zero. Neither the pooled nor the subset evidence establishes a robust staffing signal. Subgroup intervals are not adjusted for multiple comparisons.

## Implications for operators and investors

If an acquisition thesis assumes idle beds can be converted into extra procedures, ask for the actual funded roster, agency hours and contractual access to supporting services, not just occupancy or employees per bed. Our low-occupancy subgroup did not gain robust prediction from annual payroll staffing figures. Annual aggregated staffing is a poor stand-in for usable capacity in these tests. The evidence does not show that staffing is unimportant or that measuring current deployable staff improves a policy by the simulated amount. It instead supports separating an explicitly hypothetical state in the RL model from what can be measured in annual accounts.

The test excludes non-contiguous follow-ups, does not adjust for patient acuity directly, cannot distinguish recruitment from workforce productivity, and spans a major change in labour costs and post-pandemic activity. It predicts neither actual patient outcomes nor share returns. The conditional margin experiment measures patient-service income divided by net patient revenue, not the whole hospital's profit or cash flow.

## Replay

Run from research/distress:

    python fetch_pinned.py  # only if public pinned files are absent; downloads into data/
    python operational_check.py --raw /path/to/cms --verify

If verified cost_2011.csv through cost_2024.csv are already in research/distress/data, no extra arguments or downloading are needed. The optional fetch utility is already part of the wider project; it downloads all public pinned source files. All sources must match data/manifest.json. If an archived URL has moved, supply the pinned file rather than silently using a new vintage. To regenerate tables omit --verify. No patient-level data or provider-level records are exported.

- results/operational_check/coverage.csv: qualifying prior/baseline and complete next-period counts by baseline year and type.
- counts.csv: cohort counts, test staffing/contract availability and prevalence.
- scores.csv: full endpoint, model, subgroup and sensitivity Brier/AUC and paired interval results.

[CMS Hospital Provider Cost Report](https://data.cms.gov/provider-compliance/cost-reports/hospital-provider-cost-report). Source year and definition details are pinned in data/manifest.json and this script.

