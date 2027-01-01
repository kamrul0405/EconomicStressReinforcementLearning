# Buy reports only when they can change a capacity decision

## Prospective model and fair comparator

See `sequential_reports_protocol.md`, written before evaluating new results. The experiment uses the same eleven possible first-action/PPO-continuation policy branches and calibrated economics from `staff_value.py`, with the stricter service constraint relative to the flexible no-report buyer. An additional mean-reward DP menu is evaluated separately. No new PPO fit is needed: this investigation concerns a purchase policy layered on frozen learned controllers. Cost and timing assumptions are important:
- Observed before acquiring a report: current construction quote and the assumed known demand persistence. Neither buyer sees true occupancy, staffing class, emergency unit cost, or future realised demand.
- Report 1: exact high/low B occupancy; report 2: high/low staffing deployability class, 80% sensitivity and specificity.
- **All reports purchased arrive before the first capacity action**. The first label can determine whether to buy the complementary report; no delay penalty, new demand information, or physical action occurs between purchases. Report fees are charged now (normalised NPV units).
- The fixed-package buyer chooses neither, occupancy alone, staffing alone, or both prospectively conditional on quote and persistence. The adaptive buyer has identical options plus first buying one report, then conditionally buying the other. The first report fee is sunk when deciding whether to buy the second.
- Both buyers screen their potential operational response using the same calibrated context-wise service floor relative to the flexible no-report policy. Labels that are not purchased may not influence action or further information purchase. The experiment checks this by flipping unused labels in the policy table.
- If the additional expected gross value of the second report is no greater than its fee (within 1e-9), stop. For the first choice, compare expected net discounted returns after information fees. Ties within tolerance favour lower expected report count and then a fixed predeclared order.

Both rules are calibrated before scoring the existing 36 out-of-calibration stress settings (already used by the staffing study). The underlying policy remains frozen. The cash flows, report probabilities, service and expenditures are integrated exactly rather than Monte Carlo sampled. The more flexible rule cannot earn less than the best fixed package in calibration, and this is checked. Outside calibration, the rule can lose money. None of the fees are observed hospital or consultancy market prices.

## Main illustration: equal fees of 0.00025 per report, 80% staffing-label reliability

| PPO prospective choice | Mean gross NPV | Report fee | Incremental net NPV vs flexible no report | Pooled service |
|---|---:|---:|---:|---:|
| Flexible no report | 0.048453 | 0 | 0 | 91.37% |
| Always both | 0.049036 | 0.000500 | +0.000083 | 91.83% |
| Best fixed package | 0.048808 | 0.000372 | -0.000017 | 91.93% |
| Adaptive package | 0.049036 | 0.000300 | +0.000283 | 91.83% |

The adaptive portfolio improves net NPV by **0.000300** against the prospectively selected fixed package (positive mean increment in 33/36 settings, negative in 3/36; worst -0.008682). Original and new seed groups have similar increments +0.000295 and +0.000306. The independent DP menu gives +0.000298 against its own fixed-package choice.

The adaptive buyer achieves the same simulated gross value and service as always buying both at this price, but pays for the occupancy report in 80% of cases and for the staffing report in 40%; both are purchased in 40%. In expectation this is 1.2 total reports, versus 1.489 in the best fixed package and 2 for always both. It trims mean report fees by about 19.4% relative to fixed, and by 40% relative to always both. Service under the adaptive and fixed packages is no worse than the no-report buyer in each of the 360 seed-setting pairs, including each possible report outcome in those settings. This does not establish safety under other economic scenarios, and the adaptive package's pooled service is slightly below the fixed package.

The incremental benefit relative to fixed includes changes in gross return as well as report fees: the less flexible buyer can select a package that performs poorly out of calibration. The fee reduction alone accounts for 0.000072 of the 0.000300 mean increase relative to fixed. The stronger comparison with always buying both has the *same* gross return, differing only by fees in this price case.

### Example of a conditional purchase

For seed 21 and expensive construction quote 0.09, at persistence 0.9 the fixed buyer chooses both reports before seeing either. The adaptive rule buys B occupancy first. If B occupancy is high, the staffing report is not bought and the original delayed branch expands B. If B occupancy is low, the staffing report is bought; with low staffed deployability label the controller keeps the expansion at B, whereas with a high staffing label it expands A. At persistence 0.5 neither report is bought. These are prospective calibrated choices, not hindsight on test economics.

### Fees and order matter

Mean incremental net value of adaptive less best fixed-package buyer over all 36 test settings:

| Fee for B \ Fee for staffing | 0.00005 | 0.00025 | 0.00075 |
|---|---:|---:|---:|
| 0.00005 | +0.000020 | +0.000100 | +0.000472 |
| 0.00025 | +0.000300 | +0.000300 | +0.000162 |
| 0.00075 | +0.000182 | -0.000127 | +0.000018 |

At equal low fees, all 36 setting means have positive incremental value from adapting; at other fee combinations it can lose. The 0.00075 B / 0.00025 staff example yields a negative mean even before considering any additional delay/diligence overhead. Buying B first (always, while allowing adaptive purchase of the second) outperforms buying staff first by +0.000120 when B costs 0.00005 and staff costs 0.00025; the ranking reverses by -0.000120 at the reversed fees. Under equal 0.00025, the two compulsory starting orders tie in mean net value to numeric precision. The adaptive algorithm resolves equivalent orderings prospectively rather than searching for the one that performs best on test.

Changing the true accuracy, holding the 80%-calibrated policy fixed: at 60% staffing reliability adaptive exceeds fixed by +0.000672 but still loses -0.000571 relative to no report. At perfect actual binary reliability it trails fixed by -0.000071 but remains +0.001137 above no report. Thus an advantage over forced commitments is not in itself evidence of a worthwhile investment.

## Additional exploratory replay: staffing conditions may not persist

This follow-up was added after the prospective experiment. An initial staffing audit may become stale before a new asset generates value. Replay the exact frozen equal-0.00025 acquisition/action tables, both reports arriving before the first investment, and 80% staff accuracy. Physical deployability evolves exogenously after that first year, using the staffing-path experiment. The initial deployability levels and future marginal distribution averaged over initial levels are identical between cases. The actual first label has the same meaning and reliability; subsequent staffing changes are not observed by the policy. Occupancy and demand dynamics remain unchanged.

- Permanent: deployability remains at its initial value.
- Half-retained: each year, with probability one half retain previous staffing capacity; otherwise draw independently from the four test staffing levels. Conditional marginal retention is 0.5 raised to the power of the number of years since report acquisition.
- Annual reset: subsequent years draw independently from these same levels.
- Opposite after year one: staffing changes to the opposite rank's deployability level from year two and stays there (adverse diagnostic).

| PPO staffing path | Best fixed vs flexible no report | Adaptive vs flexible no report | Adaptive vs best fixed | Adaptive service breach vs flexible no report |
|---|---:|---:|---:|---:|
| Permanent | -0.000017 | +0.000283 | +0.000300 | 0/360 |
| Half retained | -0.000954 | -0.000303 | +0.000652 | 30/360 |
| Annual reset | -0.001227 | -0.000481 | +0.000746 | 30/360 |
| Opposite after year one | -0.002436 | -0.001245 | +0.001191 | 24/360 |

The separate dynamic programme comparator agrees that adaptive reporting becomes financially unattractive versus flexible no report in all three churn regimes: -0.000776, -0.001071, -0.002412. The adaptive menu retains an advantage over fixed packages even as its net value becomes negative. Selective information acquisition can be less wasteful than committing to both audits in advance, but **does not turn stale physical information into a profitable investment**. Under volatility the frozen screen also no longer preserves the flexible no-report buyer's services in all contexts. This is relevant to a hospital buyer who needs to verify not merely today's staffing availability, but how long it is likely to persist.

## Reproduction

From `research/distress`: `python sequential_reports.py --verify` checks all policy choices and values, including the extra staffing-volatility replay (using `staffing_path.py`). It reloads the original frozen PPO checkpoints and compares the permanent-staffing replay to the main experiment's corresponding rows. No GPU, additional fits or network connection needed. `values.csv` contains 95,040 outcomes (including nine fee combinations, alternative actual staff label reliabilities and calibration rows); `rules.csv` records initial report selection, purchased labels and branch decision; `volatility.csv` records the post-hoc combined experiment. The simulation verifies first choice is independent of unbought signals and the second-report decision cannot anticipate the second report's value. Values are in discounted simulation units, not dollars, a valuation estimate, an investment recommendation or evidence of an actual healthcare price.

No additional reporting delay, actual hospital audit expenditures, clinical service targets, staffing observability during the later decision periods or predictive validity of the operational conditions was measured. The sensitivity design tests illustrative uncertainty, not the probability weighting of realised economic events.

