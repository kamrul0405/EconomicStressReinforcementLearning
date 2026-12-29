# Discounted capital returns: private diagnostic operator

## Observed business context

Official RadNet filings report 21,904,904 MRI, CT, ultrasound and mammography
procedures across 11 quarters (2024Q1-2026Q3), including joint ventures.
Relative to the same three quarters of 2025, the 2026 activity increased
19.82%, 20.25%, 9.79% and 6.02%, respectively; these are reported systemwide
changes, not same-store or organic growth. Imaging-segment revenue increased
from $1,764.0m to $1,988.2m in FY2025, while adjusted EBITDA margin declined
from 15.02% to 14.32% and management-defined free cash flow/revenue from
4.73% to 4.11%. Management capex/revenue was 8.40% and 8.58%.
These ratios are issuer-defined, not reconstructed GAAP consolidated cash
flows or evidence about marginal modality profitability.

## Experimental design and results

The experiment uses disclosed volume patterns and FY2024 payment-share-based
intensity proxies, synthetic costs, starting capacity and cash contribution.
Ten matched clipped PPO fits used 10,240,000 transitions, with stochastic
rollouts on an RTX 5070 Laptop GPU. Evaluation comprises 23,552 fresh
policy/scenario/path simulations (23 policies, four cases, 256 paths).
All methods spend the same budget; no investment is the accounting baseline.
See [protocol](finance-protocol.md) for the pre-evaluation design.

| Method | Nominal 20-quarter NPV | Capex +25% NPV | Contribution -25% NPV | Six-quarter RadNet workload NPV | RadNet minimum fulfilment (%) |
|---|---:|---:|---:|---:|---:|
| Standard neural PPO | 6.38 | -3.76 | -7.78 | -9.90 | 50.92 |
| Minimum neural PPO | -1.54 | -10.48 | -13.73 | -10.69 | 50.21 |
| Equal allocation | 5.91 | -5.17 | -8.14 | -10.34 | 51.13 |
| Priority | 24.80 | 10.54 | 6.03 | -7.77 | 54.44 |
| Finance LP | 29.64 | 13.70 | 9.66 | -7.54 | 54.22 |
| Finance PPO | 27.52 | 11.98 | 8.07 | -7.78 | 54.27 |
| Balanced finance PPO | 27.46 | 11.93 | 8.02 | -7.79 | 54.24 |

NPV is in synthetic capital units (8% annual discount, 0.12 capital units
per weighted incremental procedure before compression). Finance PPO improves
the six-quarter NPV by 2.12 units versus standard neural PPO (crossed 95%
bootstrap interval 1.40 to 2.86), with minimum fulfilment +3.35 percentage
points (2.43 to 4.24) and aggregate coverage -0.30 pp (-0.37 to -0.22).
It underperforms the finance LP by 0.24 units (-0.26 to -0.23); balanced PPO
is indistinguishable from priority on NPV (-0.02, -0.05 to 0.003).
In the 20-quarter nominal simulation, finance PPO trails LP by 2.12 units
(-2.20 to -2.05). On the six-quarter replay the financial LP has a 0.214
break-even contribution per weighted incremental procedure, finance PPO
0.220, above the assumed 0.12. The overall six-quarter capital PV is 17.16
units; no terminal value is assigned. The shorter historical horizon and
stylised growth/asset assumptions make NPV comparisons with the longer
synthetic experiment inappropriate. No actual RadNet project return or
investment recommendation follows from these values.

The comparison identifies the financial objective and transparent planner
as important controls; a more complex adaptive policy is not necessarily a
better investment decision. Matched seed/path intervals are conditional on
one disclosed history and do not measure uncertainty in actual costs,
collection rates, contracts, equipment utilisation, or counterfactual demand.

[Raw source data](../data/radnet_quarterly.csv) | [Financial context](../data/radnet_financial_context.csv) |
[Summary](../results/finance/summary.csv) | [Contrasts](../results/finance/contrasts.csv) |
[Contribution/discount sensitivity](../results/finance/sensitivity.csv).
