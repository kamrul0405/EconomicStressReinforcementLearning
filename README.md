# The Hidden Economics of Survival

**Hospital investment with proximal policy optimisation and Double Q-learning**

A hospital network is about to commit to an expansion. It can buy two reports now, see the first result before paying for the second, or buy neither. The most interesting comparison is the last one.

[Decision note: the price of waiting](research/distress/ORDER_TIMING.md) · [Report ordering](research/distress/sequential_reports.md) · [Changing staffing](research/distress/staffing_path.md) · [PPO retraining](research/distress/continuation_shift.md)

## A lower research bill is not necessarily a better investment

In one modelled decision, the buyer needs to know whether B has room. If B is already busy, it expands B. If B has space, the next issue is whether that space can take the additional referrals. A favourable staffing assessment then redirects the investment to A.

With stable staffing and two equally priced reports, this rule used 1.20 reports per decision on average. It matched the gross return and service of ordering both while paying **40% less for information**. Against a buyer who chooses the best package in advance using the same assumptions, the fee saving was 19.4%. The result depends on delivery before the order deadline.

![Gains of fixed and sequential report purchases compared with no early reports](research/distress/results/case_balance/order.png)

Values are net of assumed fees, relative to a flexible buyer who orders neither. Staffing in the annual reset case has the same distribution as in the stable case; only the persistence of the first reading changes. The sequential buyer still beats the fixed package but loses to buying neither. This is a controlled simulation, not an estimate of investment returns or clinical outcomes.

### Reliability checks

- With timely delivery, the sequential rule beat the fixed package in 33 of 36 stable settings. It beat buying neither in 22. [Full comparisons](research/distress/results/case_balance/order.csv)
- Ten additional GPU-assisted fits tested training on uncertain costs. The larger gain breached the original service target in at least one case in 45 of 180 seed–setting pairs. A wider check removed those breaches on the same tests but cut the incremental financial benefit by 85.3%. This was an exploratory fix, not a prospective validation.
- The effect of combining two reports depends on the mix of hospitals modelled. Dropping the most flexible staffing level reversed the direction of the average interaction under both objectives. [Sensitivity audit](research/distress/results/case_balance/deletions.csv)

Run from the repository root with the [research dependencies](research/distress/requirements.txt) installed. No new GPU training is needed to check the archived work.

~~~bash
cd research/distress
python continuation_shift.py --verify
python continuation_shift_guard.py --verify
python staffing_path.py --verify
python staffing_path_curve.py --verify
python sequential_reports.py --verify
python cutoff_risk.py --verify
python case_balance.py --verify
python report_order_plot.py --verify
~~~

[The price of a second report](research/distress/INFORMATION_PRICES.md) · [Investment note](research/distress/DECISIONS.md) · [Model design](research/distress/staff_value.md) · [Real hospital records](research/distress/operational_check.md)

## A service commitment changes what two reports are worth

The network expects hospital A to receive 60% of displaced work, B the remaining 40%. In one simulation the buyer expands B first. Learning that B has spare beds does not change the order. Nor does a favourable staffing check on its own. **Together, the reports persuade the buyer to expand A instead.** The space at B now looks usable without an expansion.

![Joint and separate values of occupancy and staffing reports; sensitivity to staffing report accuracy](research/distress/results/information_prices/staffing.png)

The left panel compares the gain from purchasing both reports with the sum of their separate gains. Without a service requirement they overlap. When the buyer has to preserve the expected workload served, they complement one another on average. The right panel holds the rule fixed while changing the accuracy of the staffing check. Thin lines are individual training runs. Values are simulated discounted units, not percentages or dollars.

- **Test against a flexible buyer.** Both buyers see the same construction price, can choose any feasible first action and have the same learned continuation policies. The main comparison uses 36 new cost and capacity settings and ten pairs of trained policies. Both reports helped in 24 of 36 settings, before fees. A comparison without the service constraint reversed the sign of the interaction.
- **Test the simpler explanation.** A planning control gives the same direction. The result concerns how information changes a constrained purchase, not an advantage unique to reinforcement learning. [Protocol and limitations](research/distress/staff_value_protocol.md)
- **Test against observed data.** In 8,102 US hospital transitions, annual payroll staffing did not improve a forecast of growth beyond occupancy and hospital history. Annual headcount is not a measure of which beds can take the next referral. In England, recorded available beds already have to be staffed.
- **Test the policy itself.** Evaluating learned action probabilities rather than always taking the highest-scoring action produced a similar mean benefit from capacity information (8.62% versus 8.68%). [Independent evaluation](research/distress/stochastic_eval.md)

### Reproduce the extension

From a checkout with the [research dependencies](research/distress/requirements.txt) installed, run:

~~~bash
cd research/distress
python stochastic_eval.py --verify
python staff_value.py --verify
python information_prices.py --verify
python information_prices.py
python journal_front.py
python journal_back.py
~~~

These checks and figures run from stored outputs. The separate [annual staffing test](research/distress/operational_check.md) needs the pinned CMS files; use its source and hash instructions. The 36 settings are a model stress test, not independent health systems. The results do not establish a trading strategy, clinical outcomes or actual hospital profits.

## Earlier experiments

### Repricing the same investment options

The first comparison gave one manager an early report and left the other following an old purchasing plan. A tougher test lets both managers see the latest construction price and choose among the same three plans. Only one sees the occupancy report. Both must preserve expected service relative to the delayed policy.

**With five new pairs of trained policies, the report helped in the base case but added almost nothing on average across 64 stress settings.** What mattered was how many spare beds could actually be staffed. With only 4% of spare capacity usable, the report helped in 2 of 16 settings; with 15% usable it helped in 14 of 16. Both buyers assumed 10% was usable. A correct report can still lead to a bad order if a manager overestimates the capacity available.

The fractions are model inputs, not thresholds estimated from hospital outcomes. The new training seeds test repeatability, not external validity. [Ten additional GPU fits, full controls and exceptions](research/distress/robustness25.md)

### Protecting access changes the purchase

| Test | What changed | What the result means |
|---|---|---|
| Two hospitals, both reporting in year two | Getting the 40% recipient's report early captured **78.9%** of the gain from advancing both reports. | A share of an information gain, not a 78.9% return. The other site mattered more under English inputs. |
| Hold expected service at least as high in every scenario | The maximum fee for that report fell **48.3%**. | A pooled target can still leave one scenario 6.26 percentage points worse off. |
| Give purchased capacity three more usable months | On matched MRI volumes, early reporting's PPO advantage fell from **4.82% to 0.27%**. | Renters paid less up front but owned fewer continuing rights. The second interval includes zero. |
| Require peer results to be available in time | Labour cost-share error rose from **0.834 to 0.918 percentage points** across 30 US company quarters. | The apparent hindsight improvement did not survive a filing-date test. The difference is uncertain. |

![Model-optimal reports at each price and service floor](research/distress/results/access_floor/report_menu.png)

The dashed line is the same fee in every row. Optimising financial value alone buys B's report. Protecting expected service in each operating scenario buys neither. [Reproduce the pricing calculation](research/distress/access_floor.md)

![Revaluing rights to additional MRI slots](research/distress/results/network_risk/residual.png)

The same orders look different once the buyer asks which slots remain usable. Each point compares earlier with later information **within** a method; positive means earlier is better. Only the historical activity is observed. Contracts and prices are illustrative.

### Reproduce the earlier decision tests

From a checkout, use Python 3.11 and the [research environment](research/distress/requirements.txt). Run the following from the repository root. These checks use stored policies, not new training.

~~~bash
cd research/distress
python advance_report.py --verify
python price_reports.py --verify
python access_floor.py --verify
python robustness25.py --verify
python network_risk.py --verify
python network_risk_train.py --verify
python analyst_test.py --verify
python decision_limits.py
~~~

[Policy and training details](research/distress/AUDIT_GUIDE.md) · [Information timing and rollout](research/distress/READ_FIRST.md) · [Cross-policy checks](research/distress/NETWORK_GUIDE.md)

## Other capital and market tests

[Capital and markets study](research/distress/CYCLE.md) · [Hospital accounts](research/distress/hospital_cycle/README.md) · [Research log and sources](research/distress/README.md)

## The costliest delay was not the largest one

In a simulated 100-centre rollout, **two delayed regions needed $5.60m more upfront equity than four**. Two delays left 99 sites on the signing schedule by month six. Four delays caused management to slow down at 74. With the signing schedule held fixed, more delays always required at least as much funding.

![Interest sensitivity and staged rollout](research/distress/results/cycle/pacing.png)

An alternative timetable still signed all 100 sites within two years. It cut the maximum extra equity from $23.10m to $17.50m at a cost of $0.20m in expected operating net present value. This is a cash stress test at 6% borrowing cost, not a company forecast. [Assumptions and counterfactual](research/distress/CYCLE.md#1-the-funding-risk-comes-from-how-the-operator-responds)

## What the evidence supports

| Question | Result | Limit |
|---|---|---|
| Does displaced activity protect margins? | 61,006 US hospital-years, 89 closure or conversion events and 210 matched pairs. Nearby hospitals saw higher relative discharge growth. | Different pre-trends and uncertain margin effects preclude a causal reading. |
| Does observing capacity help? | Proximal policy optimisation (PPO) with capacity information generated 8.68% more simulated value than masked PPO and reached 99.65% of the exact planning benchmark. | Same controlled model, not estimated investment returns. |
| Should a network first improve reporting or its algorithm? | In the MRI simulation, receiving data two months earlier accounted for 4.88 of 6.46 percentage points of cost reduction; changing the decision rule accounted for 1.58. | Average over both orders of change. Historical NHS activity, hypothetical prices. No claim of patient benefit. |
| Do growing hospitals with low liquidity face new losses? | The 17-point raw gap in subsequent patient-service deficits shrank to 0.9 points after adjustment. | Many started in deficit. The adjusted difference is uncertain. |

## A test of investment timing

![Matched historical portfolios](research/distress/results/cycle/selection.png)

Among the same eligible healthcare companies, stock selection did better than switching subsectors in one higher-rate period. **Neither approach made money after assumed costs over the full sample.** This is a reason to investigate differences between operators, not a market timing rule. No trading policy was trained on these returns. [Matched tests and limitations](research/distress/CYCLE.md#2-did-the-cash-flow-signal-travel-across-subsectors)

## Earlier benchmark and capital checks

Use Python 3.11. The original continuous-control reproduction and healthcare research have separate [benchmark](requirements.txt) and [research](research/distress/requirements.txt) environments. In the research environment:

```bash
cd research/distress
python verify_models.py
python feed_verify.py
python network_checks.py
python cycle_verify.py
python cycle_cash_check.py
```

See the [network guide](research/distress/NETWORK_GUIDE.md) for frozen policy evaluation and training, and the [capital study](research/distress/CYCLE.md#reproduction) for data requirements. Public files include aggregate results, selected filing facts, trained policies and simulation schedules. They exclude the private manuscript, raw third-party downloads and stock price histories.

The original benchmark reproduces PPO-Clip from [Schulman et al.](https://arxiv.org/abs/1707.06347) on InvertedPendulum using [CleanRL](https://github.com/vwxyzjn/cleanrl/tree/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb). From the root, `python research/distress/verify_baseline.py` checks the saved baseline. The healthcare environment, capacity information tests, historical audits and investment schedules are separate extensions. [Earlier EquityPPO research](docs/prior-equityppo-readme.md).

### Sources and attribution

Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/), including [NHS England diagnostic activity](https://www.england.nhs.uk/statistics/statistical-work-areas/diagnostics-waiting-times-and-activity/monthly-diagnostics-waiting-times-and-activity/). Other sources include [CMS cost reports](https://data.cms.gov/provider-compliance/cost-reports/hospital-provider-cost-report), [SEC Companyfacts](https://www.sec.gov/search-filings/edgar-application-programming-interfaces), [Board of Governors via FRED, DGS3MO](https://fred.stlouisfed.org/series/DGS3MO) and historical equity adjustments via Yahoo Finance. Source terms apply. See the [research log](research/distress/README.md) for data provenance, inherited code, assistance and limitations.
