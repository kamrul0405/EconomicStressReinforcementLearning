# When a partial delay needs more cash than a complete delay

**A capital allocation study and a separate test of healthcare equities.** The capacity model suggests a question for an investment committee: *what will we have already committed when the first delays arrive?* The market evidence is much weaker. It supports comparing operators before betting on the direction of an entire subsector.

## 1. The funding risk comes from how the operator responds

In the [network study](NETWORK_GUIDE.md), four regions plan to open 100 imaging centres. A first wave can be on time or six months late in each region. Management can change later orders when it learns which regions are delayed. The original optimisation maximised expected operating net present value (NPV) within a cash limit. It did not charge interest on a facility. Here I keep those schedules fixed and ask what happens if the operator borrows part of the money.

Assume a $436m funding envelope, comprising $174.4m equity and a $261.6m committed line. Unused cash earns nothing. Negative balances accrue interest monthly at 6% effective annually. Cash receipts repay borrowings first. There are no tax shields, fees, dividends, covenant tests or refinancing events. Each site costs $4m before opening costs. [Lumexa's 2025 report, pp. 16–18](https://www.sec.gov/Archives/edgar/data/2071288/000119312526187335/d318733dars.pdf#page=18) informs the scale, not the terms or results. This is **not** a forecast for Lumexa.

![Additional equity at each level of delay](results/cycle/pacing.png)

The largest extra equity requirement was **$23.10m when two regions ran late**, against **$17.50m when all four ran late**. With two delays, the month-six decision still takes commitments to 99 sites. With four delays it stops at 74. The worse operating shock prompts a more defensive decision.

**Check the mechanism.** Keep the fast schedule unchanged and increase the number of late regions from zero to four. Additional equity rises from $16.44m to $35.68m; there is no hump. Cross every original schedule with every first-wave outcome and the same ordering holds within each schedule. The reversal comes from the response, not from delays being beneficial. [Schedule matrix](results/cycle/cross_schedule.csv)

**A practical alternative.** Keep the credit line fixed. Suppose the sponsor has budgeted only the extra $17.50m indicated by the all-delay stress. Move the fewest possible month-six commitments to month 24, holding every other date fixed. With zero through four late regions the numbers deferred are **0, 2, 8, 4 and 0**. All 100 sites are still signed by month 24. This reduces the maximum equity top-up by **$5.60m** at a cost of **$0.198m in expected operating NPV** ($61.285m to $61.088m). A reserve is not an expense or a saving in profit. This is a restricted scheduling rule, not a new global optimum or a levered equity valuation.

| Interest on drawings | Largest top-up, original | Largest top-up, staged | Expected operating NPV forgone |
|---|---:|---:|---:|
| 3% | $11.67m | $8.87m | $0.115m |
| 6% | $23.10m | $17.50m | $0.198m |
| 9% | $33.51m | $25.83m | $0.327m |

Each row recomputes the reserve and rule. The two-delay outcome remains most demanding in this central design, not necessarily for other approval dates or cash ramps. [Funding sensitivities](results/cycle/funding.csv) include alternative equity shares and review dates.

**Method.** The late probability per region is 20%, independent for expected values. The last column uses these weights, a 12% operating discount rate and identical ten-year lives. Funding instead covers every modelled first-wave count and every combination of on-time or late follow-on signing cohorts; no probability weighting. A reverse monthly calculation finds minimum initial equity, then a separate forward bisection checks it using independently constructed cash streams. The 6% loan rate here is an assumption, not the 3% Treasury cutoff below. This extension uses cash arithmetic and integer schedules, not a reinforcement learning stock trader.

## 2. Did the cash-flow signal travel across subsectors?

For each issuer, take operating cash flow less cash purchases of property and equipment, divide by revenue, then measure the year-on-year change in this trailing margin. A larger number can reflect stronger collections, lower interest or a fall in capital spending. The market test compares two ways to use the same number at the same dates:

* **Company selection:** buy the top third and short the bottom third within each eligible group, giving groups equal weights.
* **Rotation:** rank the groups by their median change. Buy the two highest groups and short the two lowest, equally weighting companies inside each.

![Company selection vs rotation](results/cycle/selection.png)

Across the one stretch of higher yields, company selection beat rotation by **6.55 percentage points annualised** (descriptive paired block interval 2.21 to 12.30). This comparison uses equal group weights and excludes DHR throughout because of a flagged adjustment. The earlier +4.60% high-rate estimate used equal weights across three research samples and different coverage. Neither estimate is live performance.

| Check | What changed |
|---|---|
| Remove one company or group, then rerank | The higher-rate difference stayed positive in 54 issuer and 11 group omissions. These tests overlap. |
| Merge to six broader business groups | Difference +5.06 points; interval −1.11 to +11.60. The degree of industry detail matters. |
| Move the 16-quarter high-rate label around the sample | 11 of 50 circular placements produced an absolute change in the selection-minus-rotation gap at least as large. Calendar time could explain it. |
| Regress the selection book on SPY and XLV minus SPY | Higher-rate annualised intercept +2.38%, down from +4.96% unadjusted net. Only 16 observations, not a full risk model. |
| Ignore improvements attributable to lower capex intensity | Higher-rate selection falls to +2.53%, rotation to −1.83%. We cannot tell disciplined spending from underinvestment. |
| Full period | Both lost money after assumed costs: −0.89% and −1.26% annualised. No reliable rotation instruction. |

The original rotation test prioritised the **capex-adjusted** rule: the smaller of the change in operating cash margin and the change after capex. It returned −0.24% net annualised overall. The paired comparison above followed that result and uses the original unadjusted signal to test whether the earlier stock finding travelled. Neither test is a new holdout. [Initial plan](CYCLE_PLAN.md) · [Count correction and follow-up](CYCLE_FOLLOWUP.md) · [All signals](results/cycle/comparison.csv) · [Paired results](results/cycle/paired.csv) · [Controls](results/cycle/controls.csv)

**Cash persistence.** In the capex-adjusted rotation test, the leaders' after-investment margin exceeded the laggards' by 4.22 points at formation and 1.54 points a year later on matched observations across 47 dates. This is convergence, not evidence that laggards became more profitable. Selecting on a change and then measuring a change from the same endpoint mechanically favours reversal. Over a separate second year, the relative change was −0.75 points (−2.69 to +1.14; 43 dates). Missing outcomes can select survivors. [Level and complete-case checks](results/cycle/persistence.csv)

**Scope.** 2,258 screened issuer-dates from 54 issuers, 484 eligible group-dates, 11 inherited groups with at least three companies each when used. Some labels overlap economically. Rebalance quarterly from March 2014 through June 2026, exit through September 2026. Both books have 50% long and 50% short gross allocations; deduct 45 basis points per quarter including assumed borrow, 112.5 in stress. Figures are four times arithmetic quarterly means, not compound returns. Group ties break alphabetically. Use a $5 prior-session screen and five-session information lag. Higher rate means [US three-month Treasury yield](https://fred.stlouisfed.org/series/DGS3MO) at least 3% at information cutoff (September 2022 through June 2026 formations). Intervals resample four-quarter circular blocks 10,000 times within each window. They do not correct for multiple comparisons, survivorship, revised filings, stock availability, trading capacity, corporate actions or one contiguous regime. [Original methodology](README.md#market-extension-a-falsifiable-equity-test-separate-from-ppo)

## 3. Two checks before acting on the signal

**Hospitals.** Across [37,800 US hospital transitions](hospital_cycle/README.md), the raw comparison can confuse an inherited deficit with a new problem. Among 1,556 recent growers in the higher-rate window, 69.4% of those with current assets below current liabilities recorded a patient-service deficit next year, versus 52.4% of peers. The adjusted gap was 0.9 percentage points (−4.3 to +6.1). Among those already in deficit, 83.7% vs 82.7% remained there. The pre-specified deterioration interaction was inconclusive. Ask whether the *additional* activity pays for staffing, equipment and collection delays; a negative starting service margin alone should not veto a project.

**Listed operators.** For 470 of 537 growing issuer-year observations with comparable reported cash interest, adding interest back to both years changed the sign of improvement in 14 cases. This is a limited accounting check, not free cash flow to the firm. Match accession, fiscal dates, filing date and the same tag (InterestPaidNet, then InterestPaid). Exclude ambiguous values. See [annual results](results/cycle/interest.csv).

A concrete example is [Lumexa's September 2026 filing](https://www.sec.gov/Archives/edgar/data/2071288/000119312526456953/lmri-20260930.htm), cash flows, note 4 and MD&A. Comparing nine months with nine months, operating cash minus cash equipment purchases and finance lease principal went from −$24.183m to +$30.897m. Of the $55.080m improvement, $40.120m corresponds to lower cash interest and $13.805m to higher joint venture distributions. The $1.155m remainder is not a productivity estimate. Joint venture distributions already reflect their equipment payments, and $20.860m in new equipment leases was noncash at inception. Do not charge either twice.

**What would change the conclusion?** Link each operator to its sites and their scheduled openings, first billable scans, collections and remaining irrevocable commitments as known at each filing. Test whether access to funding predicts subsequent operating surprises beyond prior margins, size and leverage. Only then test abnormal returns against expectations in an untouched period with delistings and realistic borrow. Neither the NHS simulations nor the US hospital accounts identify public stock returns.

## Reproduction

From this folder, using the research environment, these checks run without raw market prices:

```bash
python cycle_verify.py
python cycle_interest.py --verify
python cycle_funding.py --verify
python cycle_response.py --verify
python cycle_pacing.py --verify
python cycle_cash_check.py
python cycle_figure.py
python cycle_pacing_figure.py
```

The public checks recompute from aggregate strategies, selected SEC facts and operating schedules. For the original [hospital files and checksum verification](hospital_cycle/README.md), use the separate instructions. Rebuilding security selection requires permitted price data; quote series, per-security holding returns and market snapshots are not distributed. With locally rebuilt market and market_challenge inputs per the [research log](README.md), run `python cycle.py --verify`, `python cycle_matched.py --verify` and `python cycle_controls.py --verify`. To check extraction from corresponding SEC caches, use `python cycle_interest.py --extract . --verify`. All have been checked against the original local inputs. Later vendor or filing revisions can change results.
