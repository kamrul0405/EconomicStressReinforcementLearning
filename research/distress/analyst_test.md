# What can the first hospital operator tell us about the rest?

A buyer can ask for a private capacity report. An equity analyst usually has to wait for public results. We tested whether a hospital operator that files first gives an analyst a useful reason to change the labour budget forecast for the next operator. **The reporting calendar picked the peers.** One company, Community Health Systems (CYH), appeared in 25 of 30 updates and was the only available peer in 14. In hindsight, looking across the full peer group gave a lower average error. The timely version did not.

## The decision an analyst faces

On 24 April 2025, [CYH's first-quarter filing](https://www.sec.gov/Archives/edgar/data/1108109/000095017025058115/0000950170-25-058115-index.htm) put labour expense at 43.43% of revenue. Our benchmark was 42.67%. Passing half the difference through to other companies raised their labour forecasts by 0.38 percentage points (pp). The companies reported on different days. The update moved one forecast closer and two further away.

| Q1 2025 target | Own history | After CYH | Reported | Change in absolute error |
|---|---:|---:|---:|---:|
| [HCA Healthcare](https://www.sec.gov/Archives/edgar/data/860730/000095017025061895/0000950170-25-061895-index.htm) | 43.87% | 44.25% | 43.65% | +0.38 pp |
| [Universal Health Services](https://www.sec.gov/Archives/edgar/data/352915/000095017025067010/0000950170-25-067010-index.htm) | 47.15% | 47.53% | 47.59% | −0.38 pp |
| [Tenet Healthcare](https://www.sec.gov/Archives/edgar/data/70318/000007031825000017/0000070318-25-000017-index.htm) | 42.26% | 42.64% | 40.57% | +0.38 pp |

That example illustrates the timing rule, not its typical accuracy. A high labour share can mean higher wage costs or lower revenue per employee. Before moving an earnings estimate, check whether the companies serve the same labour markets, operate comparable services and have similar reimbursement contracts. Those are proposed checks, not explanations established by these data.

## Test and results

Quarterly filings from HCA, UHS, Tenet (THC), CYH and Ardent Health (ARDT) yielded 66 observations with the necessary history out of 75 possible in Q1 2023 to Q3 2026. Nine earlier ARDT observations lacked history. Only **30 of 66** had an earlier peer. We used exactly those 30 observations for each comparison below. Lower mean absolute error is better.

| Peer information available | Labour share error, pp | Pretax margin error, pp |
|---|---:|---:|
| Own history only | 0.834 | 4.645 |
| All peers, even if not yet public (hindsight only) | 0.780 | 4.485 |
| Same number as timely peers, averaging errors over every possible subset (hindsight only) | 0.834 | 4.504 |
| Periodic filings available before the target event | 0.918 | 4.475 |

The timely update improved 9 labour forecasts and worsened 21. Its error difference from own history was +0.085 pp (95% resampling interval −0.083 to +0.228). Pretax error fell in 19 of 30 cases, by 0.170 pp on average across all 30 (difference −0.170; interval −0.381 to +0.010). Neither difference was conclusive. The apparent pretax improvement does not validate the proposed labour mechanism: the operating line it was meant to predict became less accurate on average.

**Was it just too few reports?** After seeing the concentration in CYH, we held the number of peer filings fixed for each target and averaged the error over all equally sized subsets of other companies that eventually reported. Relative to that benchmark, timely reports added 0.084 pp of labour error (interval −0.004 to +0.179). Removing CYH as both source and target left just 11 updates and reversed the direction of the labour result. The calendar changes the composition of the sample as well as the amount of data. These comparisons cannot separate a systematic early-filer effect from chance, or establish that any one company is a poor comparator.

With the own-history forecast retained when no report was ready, labour error across all 66 went from 0.907 to 0.945 pp; pretax error across 64 complete observations went from 3.580 to 3.501 pp. Requiring at least two weekdays of lead time left 25 updates and did not change the direction of either comparison. Weekdays do not account for exchange holidays.

## What was known and when

* The baseline averages the company's preceding quarter and the same quarter a year earlier. A surprise means actual labour expense as a percentage of revenue minus this benchmark, **not** a miss relative to analyst consensus. Add half the median peer surprise to labour share and subtract it from pretax margin, holding all other costs and sales constant. No fitting, weight search or forecast adjustment after seeing the results.
* The target cutoff is the earlier of its first post-quarter Form 8-K Item 2.02 event date (or filing date if earlier) and its periodic filing. Only other companies' same-quarter 10-Q or 10-K financials filed and accepted on strictly earlier dates count. Current and prior components are checked against the dated filing history. The results event may be a preliminary announcement or another item bundled with results. We deliberately exclude any numbers an analyst might have extracted earlier from press releases or calls. This is a retrospective event-time comparison, not a live trading strategy or a test of all public information.
* Ratios are consolidated company measures. They can reflect reimbursement, acquisitions, divestitures and exceptional gains as well as staffing. Fourth quarters use full year less the first nine months as filed. Two pretax histories are incomplete. Five companies do not represent the sector, and their reports do not measure the spare capacity in the simulation.
* Each issuer-quarter counts once. The intervals are paired percentile ranges from 10,000 resamples of whole calendar quarters with replacement, keeping issuers together within quarters. There are only 14 distinct quarters with updates. This does not resolve serial dependence or selection into the sample. The panel had been studied before. This is an exploratory test, not an independent replication, causal result or evidence of excess stock returns.

## Reproduce offline

Run from this directory with the project Python dependencies:

    python analyst_test.py --verify

This reconstructs the financial ratios from signed period facts in `results/filing_forecast/filing_audit.csv`, cross-checks `quarterly_panel.csv`, matches filing dates and accessions, and checks every peer set, prediction and summary. A fabricated same-day peer with an extreme surprise must leave the earlier forecast unchanged. Omit `--verify` to regenerate computed outputs. The default replay does not need network access.

The dated source is [SEC EDGAR submissions](https://www.sec.gov/search-filings/edgar-application-programming-interfaces). In `results/analyst_test`, `event_dates.csv` includes archive links, source URLs and the hashes of the original API responses. `calendar.csv` records target exclusions and cutoffs; `forecasts.csv` and `infeasible.csv` separate available information from hindsight. `count_control.csv` contains the subset diagnostic. `scores.csv` includes the two-weekday and issuer deletion checks. In the last two rows only, the comparator is the same-count diagnostic rather than own history.

The original decision rule is recorded in `analyst_test_plan.md`. To inspect changes to the public filing metadata separately, run `python analyst_test_dates.py new_snapshot`. SEC submissions roll forward, so live response hashes will change. Keep the supplied snapshot for replication.

