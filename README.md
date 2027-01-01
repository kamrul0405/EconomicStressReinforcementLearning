# The Hidden Economics of Survival
**Reinforcement learning and the redistribution of value in healthcare markets**

A neighbouring hospital closes, an imaging network gains patients, or a provider opens new sites. Who can actually finance the extra work? This project separates three questions: where demand goes, which investments are worth making, and whether the operator can fund them before the cash arrives.

[Capital and markets study](research/distress/CYCLE.md) · [Hospital accounts](research/distress/hospital_cycle/README.md) · [Regional policy tests](research/distress/NETWORK_GUIDE.md) · [Methods and sources](research/distress/README.md)

## The costliest delay was not the largest one

In a simulated 100-centre rollout, **two delayed regions needed $5.60m more upfront equity than four**. Two delays left 99 sites on the signing schedule by month six. Four delays caused management to slow down at 74. With the signing schedule held fixed, more delays always required at least as much funding.

![Interest sensitivity and staged rollout](research/distress/results/cycle/pacing.png)

An alternative timetable still signed all 100 sites within two years. It cut the maximum extra equity from $23.10m to $17.50m at a cost of $0.20m in expected operating net present value. This is a cash stress test at 6% borrowing cost, not a company forecast. [Assumptions and counterfactual](research/distress/CYCLE.md#1-the-funding-risk-comes-from-how-the-operator-responds)

## What the evidence supports

| Question | Result | Limit |
|---|---|---|
| Does displaced activity protect margins? | 61,006 US hospital-years, 89 closure events and 210 matched pairs. Nearby hospitals saw higher relative discharge growth. | Different pre-trends and uncertain margin effects preclude a causal reading. |
| Does observing capacity help? | Proximal policy optimisation (PPO) with capacity information generated 8.68% more simulated value than masked PPO and reached 99.65% of the exact planning benchmark. | Same controlled model, not estimated investment returns. |
| Should a network first improve reporting or its algorithm? | In the MRI simulation, receiving data two months earlier accounted for 4.88 of 6.46 percentage points of cost reduction; changing the decision rule accounted for 1.58. | Average over both orders of change. Historical NHS activity, hypothetical prices. No claim of patient benefit. |
| Do growing hospitals with low liquidity face new losses? | The 17-point raw gap in subsequent patient-service deficits shrank to 0.9 points after adjustment. | Many started in deficit. The adjusted difference is uncertain. |

## A test of investment timing

![Matched historical portfolios](research/distress/results/cycle/selection.png)

Among the same eligible healthcare companies, stock selection did better than switching subsectors in one higher-rate period. **Neither approach made money after assumed costs over the full sample.** This is a reason to investigate differences between operators, not a market timing rule. No trading policy was trained on these returns. [Matched tests and limitations](research/distress/CYCLE.md#2-did-the-cash-flow-signal-travel-across-subsectors)

## Run the checks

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
