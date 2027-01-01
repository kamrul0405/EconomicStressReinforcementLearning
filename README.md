# The Hidden Economics of Survival

**Hospital investment with proximal policy optimisation (PPO) and Double Q-learning**

Where should a hospital network check spare capacity first? A hospital expecting most of the referrals might need to expand whatever the report says. A smaller hospital could be close enough to the decision boundary for the answer to change its order.

[Decision note for investors and operators](research/distress/DECISIONS.md) · [Service constraints](research/distress/access_floor.md) · [Imaging contracts](research/distress/network_risk.md) · [Filing dates](research/distress/analyst_test.md)

## A report or a more flexible buyer?

The first comparison gave one manager an early report and left the other following an old purchasing plan. A tougher test lets both managers see the latest construction price and choose among the same three plans. Only one sees the occupancy report. Both must preserve expected service relative to the delayed policy.

**With five new pairs of trained policies, the report helped in the base case but added almost nothing on average across 64 stress settings.** What mattered was how many spare beds could actually be staffed. With only 4% of spare capacity usable, the report helped in 2 of 16 settings; with 15% usable it helped in 14 of 16. Both buyers assumed 10% was usable. A correct report can still lead to a bad order if a manager overestimates the capacity available.

The fractions are model inputs, not thresholds estimated from hospital outcomes. The new training seeds test repeatability, not external validity. [Ten additional GPU fits, full controls and exceptions](research/distress/robustness25.md)

## Protecting access changes the purchase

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

## Reproduce the decision tests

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
