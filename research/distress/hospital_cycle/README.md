# Does tight liquidity turn hospital growth into a warning signal?

A hospital can grow and remain loss-making without becoming more fragile. The difference matters when deciding whether to finance another site.

In the higher-rate window, **69.4%** of recent growers with current assets below current liabilities recorded a patient-service deficit the next year, compared with **52.4%** of other growers. But many started in deficit: **76.8% versus 56.7%**. Once starting margin, occupancy, size, type, state and year are accounted for, the 17.0 percentage point gap falls to **0.9 points** (95% interval −4.3 to +6.1). The sign changes with a more flexible starting-margin adjustment. A patient-service deficit excludes other income; it is not a hospital-wide loss, default or closure.

| Recent growers at higher rates | Thin liquidity | Other |
|---|---:|---:|
| Starting in deficit: still in deficit next year | 174 of 208 (83.7%) | 602 of 728 (82.7%) |
| Starting at or above break-even: in deficit next year | 14 of 63 (22.2%) | 71 of 557 (12.7%) |
| All observed follow-ups | 188 of 271 | 673 of 1,285 |

The second row is a reason to investigate newly exposed hospitals, not a validated trigger. Only 63 observations have thin liquidity and a non-negative starting margin. Observations are annual transitions, not independent hospitals.

## What changes with rates?

The [primary analysis](PLAN.md) asks about **deterioration**, not the level of profitability. Does the difference in margin-decline risk between thin and other hospitals widen more for growers than for the rest when rates are high? Growth means annualised discharges rose more than 5% in the fiscal year just completed. The risk event is a fall of more than one percentage point in net income from service to patients divided by net patient revenue in the following year.

| Adjusted change in the thin-minus-other risk gap, high vs low rates | Percentage points | 95% interval |
|---|---:|---:|
| Recent growers | +3.71 | −2.99 to +10.40 |
| Remaining hospitals | +1.28 | −3.10 to +5.66 |
| **Difference between these changes** | **+2.43** | **−3.92 to +8.78** |
| Same difference excluding outcomes in 2020–22 | +0.44 | −6.61 to +7.49 |
| Same difference restricting to hospitals in both windows | +1.23 | −5.13 to +7.59 |

The primary result is inconclusive. The analogous contrast for whether the reported fixed-asset balance rose is +2.30 points (−5.98 to +10.58). Asset balances can change through depreciation, disposals and acquisitions. They do not establish how much cash was invested or how good the decision was.

**Why timing matters:** substituting growth achieved *during the outcome year* flips the primary contrast to −7.83 points. The paired shift is −10.26 points (−20.22 to −0.30). Conditioning on the future selects a different group, including hospitals that could absorb extra activity. It is not an implementable signal or proof that growth prevents losses.

## Could a hospital or investor have screened for deficits?

A [follow-up diagnostic](FOLLOWUP.md) used 26,646 transitions with outcomes through 2021 to estimate the fraction entering or remaining in deficit by starting margin sign, then split each cell by liquidity. Lower Brier scores mean smaller squared errors for the next-year deficit probability.

| High-rate growers, by starting year | Observations | Margin sign only | With liquidity |
|---|---:|---:|---:|
| 2022 | 496 | 0.13660 | 0.13657 |
| 2023 | 1,060 | 0.13334 | 0.13320 |
| Both | 1,556 | 0.13438 | 0.13427 |

Adding liquidity barely changed error (−0.00011, paired interval −0.00025 to +0.00004). Simply repeating the sign of the prior margin classified 84.3% correctly, versus 51.4% for predicting deficits from thin liquidity alone. The historical split avoids fitting to the later outcomes, but this diagnostic was motivated by the observed gap. Reports may be revised or published after year-end; this is not a point-in-time backtest.

For a capital committee, separate inherited losses from the marginal economics of additional procedures. Ask for incremental receipts, staffing costs, dates of payment and peak funding needs before deciding whether to stage expansion. For investors, the rate threshold and current ratio alone do not justify a sector switch. A stronger test would link facility-level observations to the consolidated owner, actual refinancing dates and first-publication earnings surprises. This analysis does not estimate those effects or stock returns.

## Sample and limits

- [CMS Hospital Provider Cost Report](https://data.cms.gov/provider-compliance/cost-reports/hospital-provider-cost-report), 2011–24 extracts. Prior and baseline periods must be adjacent, full-length (330–400 days), with the same provider code, facility type and state. Short-term and critical access hospitals only. See [cycle.py](cycle.py) for the original revenue, occupancy and margin screens.
- 41,822 eligible baselines before the balance-sheet screen. Removing missing or negative current assets and missing or nonpositive current liabilities leaves 39,208. Of these, 1,408 lack a qualifying contiguous follow-up, leaving 37,800 transitions at 4,616 provider codes. Changes in ID, type or state and failures of data screens count as missing, not closures. Missingness varies by group; complete cases can be selected. Neither missing outcomes nor excluded hospitals are assumed healthy.
- [Federal Reserve DGS3MO via FRED](https://fred.stlouisfed.org/series/DGS3MO), latest project quarterly snapshot no later than fiscal year end, at most 100 days old. High means at least 3%. Only part of 2022 and all 2023 baselines qualify. The yield is neither a provider borrowing rate nor evidence of refinancing. One episode overlaps pandemic recovery and other shocks.
- Equal transition weights. Linear probability models include all lower-order interactions, starting margin and its square, occupancy, log beds, facility type, state and calendar year indicators. State-code clustered CR1 intervals use a t reference with clusters minus one degrees of freedom. They do not quantify independent rate-cycle uncertainty or account for multistate systems. Screen intervals hold the early risk estimates fixed. No multiplicity adjustment; subgroup checks are exploratory. No reinforcement-learning policy is fitted to these accounts.

## Reproduce

Run from `research/distress` with Python 3.11, NumPy 1.26.4, pandas 2.2.3 and SciPy 1.17.1. Use the 14 `cost_*.csv` files pinned in [data/manifest.json](../data/manifest.json). The optional fetch command downloads just those public CMS files and refuses changed checksums; if a source has moved, supply an archived copy matching the manifest. No provider-level files are published here.

```bash
python hospital_cycle/fetch_costs.py --raw /path/to/cms
python hospital_cycle/cycle.py --raw /path/to/cms --verify
```

Omit `--verify` to regenerate aggregate tables. [Rates](../results/market_challenge/rates.csv) use the existing quarterly cut dates, not month-end interpolation. [Coverage](coverage.csv) and [cells](cells.csv) report selection. [Contrasts](contrasts.csv) gives differences in percentage points; “nongrower” there means not above the growth threshold. [Screen](screen.csv) and [persistence](persistence.csv) report fractions.