# The Hidden Economics of Survival

**Hospital investment with proximal policy optimisation and Double Q-learning**

One hospital is almost full. Another has beds but may lack staff for the next referrals. Buying an occupancy report before commissioning a staffing assessment can save money. It can also delay the one result that would have changed a costly order.

[Decision-matched comparison](research/distress/matched_start.md) · [Bayesian vendor audit](research/distress/bayes_audit.md) · [Paired risk study](research/distress/risk_timing.md) · [Reproduction guide](research/distress/REPLAY_CORE.md)

## The saving depends on the alternative

Two hospitals plan for six years of uncertain demand. The hospital controller learns investment decisions. A separate rule prices the information available before the first purchase. We evaluate the alternatives on the same demand, prices and possible reports.

| Stable staffing, timely reports | Mean reports | Expected service | Net gain vs neither¹ |
|---|---:|---:|---:|
| No early reports | 0.00 | 91.37% | 0.000 |
| Choose a package before seeing either result | 1.49 | 91.93% | −0.017 |
| Always buy both | 2.00 | 91.83% | +0.083 |
| Buy both only where a result can change the plan | 1.60 | 91.83% | +0.183 |
| Decide whether to buy the second after seeing the first | 1.20 | 91.83% | +0.283 |

¹ Thousandths of a normalised net present value unit, after a fee of 0.00025 per report. Ten trained pairs, 36 equally weighted cost and capacity settings, 12 operating contexts. These are not actual hospital returns.

Ordering in stages saved **40%** of fees relative to always buying both. Half the saving was available without waiting: skip investigations that cannot change the plan. Against a buyer who skips those same cases and buys the reports together elsewhere, the fee saving is **25%**, with identical decisions when results are timely. Against a package chosen upfront, the saving is **19.4%**, with slightly lower expected service. [Exact decision trees](research/distress/branch_certificate.md) · [Where gains and shortfalls arise](research/distress/signal_attribution.md)

## The same delivery rate can imply opposite decisions

At 90% independent on-time delivery, ordering in stages gained 0.000035 on average over selective simultaneous ordering. It lost on just 1.17% of paired deployments, but those losses averaged more than 53 report fees. Changing which results were late reversed the ranking without changing average punctuality. If the second order can be delayed, both the service-level agreement and the fallback action matter.

- [Report order under uncertain delay](research/distress/robust_deadline.md): 61 of 72 actionable cases favoured waiting under a uniform calibration. None cleared a stricter screen requiring an advantage under each of three possible delay patterns.
- [Quality and timeliness together](research/distress/vendor_dependence.md): the same marginal accuracy can conceal different performance among reports that arrive in time.
- [Cost of a more elaborate policy](research/distress/order_policy.md): a delay-aware mixture improved the average by only 0.000009 over the original ordering rule and lost in 20 of 36 settings.

## An audit score needs a denominator

![Hypothetical Bayesian vendor evaluations and initial report purchases](research/distress/results/decision_risk/checks.png)

The left panel shows 80% observed accuracy in three hypothetical verification sets. The right keeps eight correct classifications in ten, but changes whether mistakes overstate or understate usable capacity. Bar lengths count the first action in 90 combinations of price, demand persistence and training seed. These are not actual vendor records. [Assumptions, alternative priors and validation value](research/distress/bayes_audit.md)

## Liquidity and final value differ

![Monte Carlo investment paths and funding requirements](research/distress/results/decision_risk/cash_paths.png)

Left: the first 180 paths from a separate 120,000-draw stress test. The median and dashed 5th and 95th percentiles use all draws. Right: darker cells contain more paths. Of 79,974 paths finishing with positive discounted value, 12,274 required more than the 0.10 cash reserve along the way. [Path counts](research/distress/results/decision_risk/liquidity.csv) · [Retraining under uncertainty](research/distress/continuation_shift.md)

## Check the evidence

From a full checkout, the quick check uses only the Python 3.11 standard library. It does not train models or download data.

~~~bash
python -I -S research/distress/replay_core.py
~~~

For the CPU replay, install the [research dependencies](research/distress/requirements.txt) in a separate environment. The [guide](research/distress/REPLAY_CORE.md) distinguishes replay from training and rebuilding the source panel.

~~~bash
python research/distress/replay_core.py --full
cd research/distress
python robust_deadline.py --verify
python cash_paths.py --verify
python audit_plot.py --verify
~~~

## Study boundaries and earlier work

The US comparison covers 210 matched pairs around 89 rural closures or conversions. Discharge growth was higher nearby; the margin difference was uncertain and pre-existing trends differed. The two-site policy experiments are simulations. The NHS England replay uses observed imaging activity and hypothetical contracts, not measured savings. No test establishes a clinical effect, a sector-wide forecast or a trading strategy.

[Hospital history](research/distress/operational_check.md) · [Imaging contracts](research/distress/network_risk.md) · [Hospital capital allocation](research/distress/INFORMATION_PRICES.md) · [Filing dates](research/distress/analyst_test.md) · [Capital markets](research/distress/CYCLE.md) · [Original comparison](research/distress/benchmark_windows.md)

The scaled benchmark reproduces PPO-Clip from [Schulman et al.](https://arxiv.org/abs/1707.06347) on InvertedPendulum using [CleanRL](https://github.com/vwxyzjn/cleanrl/tree/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb). From the root, `python research/distress/verify_baseline.py` checks the saved baseline. The healthcare environment, capacity information tests, historical audits and investment schedules are separate extensions. [Earlier EquityPPO research](docs/prior-equityppo-readme.md).

### Sources and attribution

Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/), including [NHS England diagnostic activity](https://www.england.nhs.uk/statistics/statistical-work-areas/diagnostics-waiting-times-and-activity/monthly-diagnostics-waiting-times-and-activity/). Other sources include [CMS cost reports](https://data.cms.gov/provider-compliance/cost-reports/hospital-provider-cost-report), [SEC Companyfacts](https://www.sec.gov/search-filings/edgar-application-programming-interfaces), [Board of Governors via FRED, DGS3MO](https://fred.stlouisfed.org/series/DGS3MO) and historical equity adjustments via Yahoo Finance. Source terms apply. See the [research log](research/distress/README.md) for data provenance, inherited code, assistance and limitations.
