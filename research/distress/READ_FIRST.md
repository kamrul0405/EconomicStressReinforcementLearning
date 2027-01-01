# The Hidden Economics of Survival | Reading the results

The US study and the UK analysis address different questions. The US panel describes outcomes near a rural closure or conversion. The English experiments test the decision rule on different bed occupancy and activity data. Neither the matching exercise nor the imaging replay shows that rolling out a particular policy would deliver real cash savings.

## What to run

From research/distress, after installing the dependencies described in README.md:

    python distribution_check.py --verify
    python decision_curves.py

The first checks the derived tables in results/distribution without changing them. The second regenerates the current Figures 1, 2 and 9 as closure.pdf, mechanism.pdf and accuracy.pdf, and the 801-point sweep per action as curve.csv. It requires NumPy, pandas, SciPy and Matplotlib. No internet, weights training or GPU is needed. AUDIT_GUIDE.md covers the underlying information and access experiments, NETWORK_GUIDE.md the imaging and pricing experiments. Figure numbers in earlier research logs are historical.

Figure 2 holds both baseline occupancies at the upper US development quartile, sets installed assets to zero, fixes routing at 60:40 and varies displaced demand continuously. This is a one-period diagnostic, not additional training data. Indicators in the model take the value one when the stated condition holds and zero otherwise. The endpoints are independently checked against the model table. The high-load crossing of the two expansion curves is solved by bracketing between 0.30 and 0.36 (0.329557). Equal expansion costs cancel. At a small enough load the actions can also tie because all demand fits; the marked crossing concerns the reversal at higher demand.

## Who benefits when the network saves?

Input: results/scarcity/feed/cross_ledger.csv. The two schedules are bit masks 7 and 28, covering months 1–3 and 3–5. For each service, method, group, start month and seed, saving = late bill minus early bill. The code checks the rental, purchase, spot and overflow reconciliation. PPO seeds are paired then averaged; deterministic methods are counted once. A positive result requires more than 0.000001 cost units.

- group_window.csv includes all 202 service/group/windows for each of three methods. Groups are not individual hospitals. UK totals use UK statistics; this operational sample covers England only.
- periods.csv compares three six-month periods, two services and three rules. All 18 aggregate differences favour the earlier schedule. These are dependent comparisons on shared activity, not 18 independent tests.
- incidence.csv pools observed windows within group and method. It reproduces the aggregate saving percentages in Table 9. Gross gains sum the positive differences; offset_pct measures the share of those gains absorbed by higher costs elsewhere.
- breadth.csv asks whether each group saves across all three methods after pooling its windows. The stricter final column requires a saving in every period with every method, restricting to complete groups. Zero MRI groups and one CT group out of 33 meet this stricter definition. This is a stability check, not a clinical outcome.
- rollout.csv uses the first May–October window to choose groups for the same months one year later. Apply early reporting only to groups with positive first-period savings and keep the late schedule elsewhere. Compare to advancing reports everywhere over the same 33 groups. Both percentages use the total delayed bill as denominator. Five of six comparisons favour universal acceleration before any implementation fee. This is a retrospective, exploratory calculation. Neither counterfactual is observed; an actual pilot would need a valid comparator and measured implementation costs.

## Scale and sources (not model inputs)

- US CMS, 2024 National Health Expenditure Highlights, hospital care: approximately $1.6 trillion (31%). https://www.cms.gov/files/document/highlights.pdf ; publication record https://doi.org/10.1377/hlthaff.2025.01683
- ONS UK Health Accounts, published 29 April 2026, sheet 4a, E7 (HCTOT, HP.1): GBP 141,890 million in current 2024 prices, all financing sources. D7 is GBP 320,327 million for all providers. Original file SHA-256 e61a8c4b1f055e5ae9fc539c2fc96ee7d7147aa406fa25657d8e3d8a3eaede7d. https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/healthandsocialcare/healthcaresystem/datasets/healthaccountsreferencetables/2025/ukhareferencetablespublished20260429.xlsx
- The spending categories differ in scope and are not added or extrapolated to recoverable spending. Neither is a loss estimate.
- GAO-21-93, highlights and PDF p.36: 362 ZIP Code Tabulation Areas, around 2.7 million residents. The distance measure uses straight lines from geographic centres, not road travel. https://www.gao.gov/assets/gao-21-93.pdf
- Knowles et al., Emergency Medicine Journal 2019, on five English emergency departments. Median change in estimated journey time to nearest emergency department: nine minutes. Emergency department reconfiguration is not hospital closure. https://doi.org/10.1136/emermed-2018-208146

## Translating a result into a purchasing decision

Run python investment_case.py --verify after distribution_check.py --verify. The resulting investment.csv expresses each scenario per million units of the relevant delayed-report excess-work bill, not per million of hospital revenue or spending. Pounds in the paper illustrate proportional scaling, not observed prices. The ledger treats demand as given, fits each service separately, and does not estimate patient outcomes or the value of a hospital.

**All three periods, 34 groups.** Within each service and policy, average seeds before summing across observed windows. Let d_i = delayed minus early cost at group i. The gross reduction sums positive d_i, while the offset sums the magnitude of negative d_i. Divide by the total delayed cost and multiply by one million. For MRI under PPO: 51,097 minus 8,581 = 42,516. The latter is the maximum aggregate reporting cost the avoided purchases could cover in this scenario. A group facing higher costs may have no independent incentive to adopt the change. These effects should not be credited to an investor without knowing the operating contracts.

**Expansion after a pilot, separate denominator.** On the matched May–October periods one year apart, 33 groups enter. Compare accelerating every report schedule in the second period (months 1–3 rather than 3–5 for each group) to accelerating only in groups where that comparison saved money in the first period. Both scenarios use the same total second-period delayed bill as denominator. The 14 additional MRI groups under PPO contribute 12,534 per million collectively, implying an average extra cost limit of 895 per additional group if costs are identical across groups. Not every individual group benefits. The 10,000 paired resamples retain both years and schedules, draw groups with replacement and resample shared PPO seed identities with replacement. Re-select eligible groups in each draw. The 2.5th and 97.5th percentiles of the total increment are -4,303 and 36,213. The estimated increment can be negative. Holding the fitted policies and dates fixed does not incorporate training panel or calendar uncertainty, spatial dependence or the cost of piloting. This is not an independent replication.

**Patient context, not a treatment effect.** NHS England October 2026 Diagnostic Waiting Times and Activity report, tables 1 and 2: MRI 467,562 tests, CT 840,906 tests; among those waiting, 17.4% and 8.7% respectively had waited six weeks or more. Test counts are not unique patients. National values are not the study sample and are never multiplied by simulated savings. https://www.england.nhs.uk/statistics/wp-content/uploads/sites/2/2026/12/DWTA-October-2026-Report.pdf

## Timing, not access to more information (Table 9)

From research/distress run:

    python advance_report.py --verify
    python price_reports.py --verify

Both are offline. The first replays 20 trained policies (ten new GPU fits and ten earlier controls) over twelve contexts. The new fits add 78,542,100 active simulated transitions. These are not observations of 78 million patients. Full and delayed policies are reused unchanged. The new arms retain shared policy and critic rows only at t=0 for unreported occupancy. All sites report from t=1. Test logits against the exported actions, validate feasible actions, recompute discounted cash by recursion and compare with checkpoint histories and feasible exact upper bounds. For optional GPU retraining, first move the ten early_*.npz files in results/advance out of a disposable copy and run python advance_report.py --train. The existing trainer and devices are described in AUDIT_GUIDE.md. Retraining does not overwrite stored weights.

Do not confuse page 9 (choosing between different reporting arrangements) with page 10 (which part of a scheduled report to accelerate). For page 10 use feedback=reveal for every exact comparator, including the A and B columns. On the same initial states, both sites' occupancies are known by year two; the only new information is what is released before the first purchase. For each economic combination, average over persistence before comparing. If V0, VA, VB and VAB are the four exact values, the total timing gain is VAB - V0. The fraction for B is (VB - V0)/(VAB - V0). A zero denominator is missing, not a zero percent gain. See results/advance/exact.csv and replay.csv. Across 27 economic settings the full timing gain is positive in 22 at US scales and eight at English scales. The 78.9% is a base-case DP quantity and is not a cross-setting success rate.

For a model fee f per expedited site, the four net values are V0, VA-f, VB-f and VAB-2f. Let M=max(VA,VB). A single report is strictly best against neither or both only for VAB-M < f < M-V0. With equal fees choose the better single report; equality at a boundary allows a tie. When the interval is empty there need not be any economically meaningful one-report option. price_reports.py checks the upper envelope inside each interval between pairwise crossings (fees.csv). Results assume identical site fees, a common procurement choice across persistence strata, financial rewards only and an upfront fee without a financing constraint. A report is about installed capacity, not the number of patients a hospital has a duty to admit.
