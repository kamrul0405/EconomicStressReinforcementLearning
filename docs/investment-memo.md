# EquityPPO | Diagnostic imaging investment research memo
**29 December 2026 | Research case study, not a buy/sell recommendation**

## Executive view
A growing diagnostics market does not automatically generate attractive
returns on incremental capital. The operational constraints that matter to
an investor are machine utilisation, achievable reimbursement and service
mix, clinical staffing, equipment procurement, growth versus replacement
capex, debt cost, and acquisition spending. The research combines a
controlled sequential allocation model with a separate first-vintage
financial underwriting backcheck of RadNet.

### Mechanistic edge: duration, optionality and information

Control the current snapshot and stationary long-run regime distribution;
change only serial persistence. An identical state (quarter 1, one CT,
no MRI, low-headroom regime, four capital units remaining) switches from
invest to **wait** at persistence ~0.762. Highly persistent regimes show
0.169 synthetic NPV units of timing/selection value even with exactly
five nominal capital units committed, and another 0.461 from the option
not to spend. Independent regimes show zero fixed-spend timing premium.
That is 3.38% and 9.22% of the five-unit budget respectively, not annualised
returns or actual company value. The same learned policy with the regime
mistakenly classified iid loses 1.278 NPV units versus exact optimal in
the persistent context. The fifth unit of available capital has no value
in the iid case, but 0.209 units of marginal NPV in the persistent case.

Original PPO recovered only 13.8% of 78 decisive wait/invest reversals;
matched-budget exploring starts improved this to 51.5%, while potential
shaping alone achieved 14.6%. Full-context Double Q with exploring starts
recovered 76.9% and averaged 1.825 NPV against the exact 1.839 optimum
(99.3%); a transparent standalone NPV rule remains near-optimal here.
History-aware Double Q with latent persistence averaged 1.689 against
1.479 for reactive masked Double Q and 1.718 for a Bayesian model-aware
history benchmark. The fully informed optimal 1.839 makes the prior
value of perfect context information 0.121. These controlled results
identify state coverage and information, not compute alone, as the
relevant mechanisms. No claim of real security-market alpha.

**Healthcare secondary outcome:** in the persistent matched scenarios,
deadline timing raises simulated incremental opportunity fulfilment by
0.33 percentage points at the same nominal spend (95% path bootstrap
0.12 to 0.54). Abandonment increases NPV but lowers fulfilment by 11.32 pp
(-11.69 to -10.95). Service is machine-equivalent incremental activity,
not clinical success. Across seven actual RadNet quarters, selected
procedure-growth correlation with group revenue growth is r=0.966,
with adjusted EBITDA growth r=0.861; MRI+CT mix change versus EBITDA
margin change is only r=0.180. This is descriptive small-sample
triangulation; systemwide volume and consolidated financial scope differ.

**Decision framework:** expand capacity when the present value of incremental
cash contribution exceeds capital cost after realistic downside assumptions.
If the hurdle is not met, defer or reconsider the project. Benchmark an
adaptive policy against a straightforward investment planner rather than
assuming model complexity creates value.

### What the RL research establishes (conditional simulations)
| Evidence | Result | Commercial implication |
|---|---|---|
| Controlled four-region synthetic experiment | Equity gap −12.57pp; coverage −0.94pp (upper cost bound 1.22pp) | Relative procurement prices constrain utilisation and access. |
| NHS workload, 19.9m completed procedures | In pressure-ranked MRI chronological workload replay, +0.38pp coverage for the minimum-access reward vs the range reward; equity gains uncertain. | Real workload transfer does not establish clinical validation. |
| US RadNet workload, 21.9m procedures | Finance PPO NPV +2.12 synthetic units versus standard PPO; finance LP 0.24 better | Optimise contribution and benchmark alternatives, not service volumes alone. |
| Australian Medicare chart, 11 annual observations per modality | Finance PPO +11.08 units over standard PPO; LP 1.85 better; all forced-spend policies lose under joint 25% cost inflation/contribution compression | Negative downside case can warrant staging investment. |

These are hypothetical returns under disclosed **activity** patterns, not
measured financial returns or historical stock-trading profits. Australian
annual chart-digitised values are interpolated to stylised quarters.
A real organisation's actual incremental cost, staff and reimbursement are
not identified.

## Does information available at the time predict financial performance?
We reconstructed 12 quarterly SEC filing vintages (Q4 2023–Q3 2026), using
the previous quarterly filing date as the cutoff for each of seven Q1
2025–Q3 2026 nowcasts. Inputs include the reported center footprint,
prior-year revenue per reported center, adjusted EBITDA margin, recorded
cash capex and acquisitions. These are release-to-release retrospective
nowcasts, not full-quarter-ahead predictions or a live trading strategy.

| Model | Revenue MAPE | Adjusted EBITDA MAPE | Cash capex MAPE |
|---|---:|---:|---:|
| Same quarter last year | 13.86% | 18.44% | 17.48% |
| Latest year-on-year momentum | **3.00%** | 14.74% | 19.85% |
| Footprint/productivity + cash-flow bridge | 3.75% | **11.14%** | **14.65%** |

MAPE = average absolute percentage error, lower is better. The driver
bridge improves EBITDA and capex estimates relative to growth momentum,
but not revenue estimates. Cash-after-capex error is ~$27.3m MAE, and
acquisition cash spend ~$66.6m MAE. Seven quarters is a small case study;
acquisitions, weather, working capital, technology investments and JV
accounting can disrupt forecasts. This is not an RL earnings-prediction
model: the predictive backcheck is a separate transparent analyst model.

### Prospective Q4 2026 test (locked 29 December)
From 9 November 2026 filing vintage, driver bridge estimates group revenue
$661.36m, adjusted EBITDA $105.90m, operating cash $101.63m, gross cash
PPE spend $64.56m and cash acquisitions $39.26m. Growth momentum predicts
$668.57m revenue and $108.46m adjusted EBITDA. The model does not have the
unpublished full-year results or access to contracts/deal pipeline.
Compare untouched figures to the first actual release; the 2026 result
is not yet available.

## Capital deployment and value sensitivity
RadNet's imaging-center management-defined FCF (adjusted EBITDA less
management capex and cash interest) was $83.5m in 2024 and $81.7m in 2025
despite revenue growth. Bridge: EBITDA +$19.8m, capex −$22.4m, lower net
cash interest +$0.8m, net −$1.8m. Management's 2025 original $75m FCF
midpoint and component bridge $86.5m bracketed the eventual $81.7m.
Management guidance is not a forecast generated by our RL model.

| Reported consolidated cash ($m) | FY24 | FY25 | 9M25 | 9M26 |
|---|---:|---:|---:|---:|
| Operating cash flow | 233.0 | 298.8 | 214.7 | 263.6 |
| Cash PPE spend | 188.1 | 213.3 | 162.2 | 181.7 |
| Cash acquisitions | 43.7 | 133.4 | 66.5 | 315.7 |
| Remaining after both | 1.3 | −47.9 | −14.0 | −233.8 |

These are consolidated cash-flow items, not the issuer's adjusted segment
FCF. The remaining balance excludes other investing/financing flows;
negative cash after these expenditures need not imply insolvency or poor
capital allocation. Acquisition consideration may also include noncash
funding. The 9M26 rise in cash acquisition spend indicates deal-driven
capital deployment must be separately underwritten.

**Valuation scenario, not a fair-value estimate:** at the 9 November 2026
imaging-segment guidance midpoints ($2,410m revenue and $356.5m adjusted
EBITDA, 14.79% margin), a one percentage point margin change would alter
EBITDA by $24.1m. At an illustrative, not market-verified 12× EBITDA
multiple, that is $289.2m of illustrative segment value sensitivity. At
10×/12×/14×, base values are $3.57bn/$4.28bn/$4.99bn. This excludes digital
health, debt, cash, noncontrolling interests, leases, taxes and deal costs;
not a valuation of RadNet equity or recommendation. A true DCF requires
unlevered free cash flow and capital replacement, taxes, working capital,
risk-adjusted discount rates, and terminal assumptions.

## How a finance professional could use it
- **Consulting:** quantify capacity bottlenecks; prioritise staffing,
  utilisation, procurement and service-mix interventions; quantify trade-offs.
- **Private equity:** test buy-and-build and organic capex cases on
  incremental cash conversion, downside hurdles and integration assumptions.
- **Investment banking:** challenge sponsor/business plan assumptions,
  distinguish growth and maintenance capex, and build EBITDA/DCF sensitivities.
- **Hedge funds:** monitor footprint, advanced-imaging mix, realised margin,
  guidance revision, cash deployment and reporting surprises, and compare
  forecasts against subsequent public results. No verified investment alpha.
- **Research:** estimate uncertainty with held-out workloads and matched
  paths; triangulate with reported commercial evidence. Test against
  straightforward optimisers.

The external evidence is not causal proof: RadNet describes advanced-imaging
mix and reimbursement among operating drivers; Integral Diagnostics'
FY25 standalone margin declined to 19.1% from 19.5% with management citing
CT benefits and staffing pressure. Its consolidated FY25 margin improved,
reflecting different scope and merger effects. A serious diligence request
would seek asset-level procedure and reimbursement, utilisation, staffing,
fixed/variable cost, capex vintage, patient flows, payer terms and acquisition
integration data before underwriting actual future returns or value.

**Sources:** [SEC first-vintage release and acceptance-date table](../data/radnet_vintage_quarterly.csv);
[annual guidance by vintage](../data/radnet_vintage_guidance.csv);
[RadNet FY25 earnings release](https://www.sec.gov/Archives/edgar/data/790526/000168316826001385/radnet_ex9901.htm);
[Q3 2026 Form 10-Q](https://www.sec.gov/Archives/edgar/data/790526/000162828026072345/rdnt-20260930.htm);
[Q3 2026 earnings release](https://www.sec.gov/Archives/edgar/data/790526/000168316826008404/radnet_ex9901.htm);
[Integral Diagnostics FY25 investor presentation](https://integraldiagnostics.com.au/wp-content/uploads/2025/08/FY25-Investor-Presentation_26-Aug_FINAL-RELEASE.pdf);
[AIHW national imaging activity](https://www.aihw.gov.au/reports/diagnostic-services/pathology-imaging-and-other-diagnostic-services).
See [forecast protocol](financial-forecast-protocol.md),
[metric table](../results/financial_forecast/forecast_metrics.csv) and
[locked forecast](../results/financial_forecast/locked_2026Q4.csv).
