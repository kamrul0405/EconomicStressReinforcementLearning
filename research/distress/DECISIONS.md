# When is a faster report worth paying for?

**Decision note | Hospital networks and diagnostic imaging**

Start with the next order the buyer can still cancel. A capacity dashboard has little financial value if the site will sign the same staffing or equipment contract either way. Conversely, a report from the smaller recipient of displaced workload can matter more than the one from the busier site.

The evidence below comes from different tests. The hospital records describe outcomes. A model prices information under explicit assumptions. English imaging volumes let us replay hypothetical contracts. The last test asks whether a public-market analyst could observe a comparable signal in time.

## 1. Would the proposal survive a service commitment?

**A worked investment decision.** Say the quoted fee is 0.0015 per expedited report, in the model's discounted units. In year two both sites disclose their capacity anyway. At time zero hospital A expects 60% of referrals, B the rest. Compare what to buy now with waiting. For each proposal subtract the fee for every report, including ones that change no decision.

| Before the first order | Financial gain after fees | Gain after fees, preserving service in each case |
|---|---:|---:|
| Neither | 0 | 0 |
| A only | −0.001142 | −0.001299 |
| B only | **+0.000515** | −0.000458 |
| Both | −0.000447 | −0.001138 |

The same fee buys B under a financial objective and neither report under the service commitment. These are six-year simulated values relative to waiting, not prices for a live hospital. The service requirement concerns expected discounted work in each of twelve operating scenarios, not each patient, location or day.

A pooled target misses something important. It allows the network to maintain the same aggregate workload while losing **6.26 percentage points** of coverage in one scenario. Even here the buyer needs the definition of the service obligation, not just the average.

[Prices and service rules](access_floor.md) · [Values before fees](results/access_floor/fees.csv) · [Frozen policies](results/access_floor/ppo.csv)

## 2. What is the rival still entitled to use?

In England, the simulated bill covers extra tests above baseline, not the whole imaging department. Each schedule receives the same average reporting delay. The first gets fresh data early enough to change the longest commitments. With a fixed six-month expiry, a simple threshold rule with earlier information costs 2.55% less for MRI than PPO with the later schedule (paired 95% interval 0.48% to 4.59%). This is a comparison between two complete purchasing arrangements.

To isolate timing, keep the same PPO decision rule on both schedules. The saving is 2.82% for MRI and 3.13% for CT. Now change a different assumption: suppose a commitment carries rights into the next budget period. A rental expires. Treating both as worthless at the end of month six favours the strategy that rents more.

| Simulated MRI comparison | Expiry at month six | Three extra months | Six extra months |
|---|---:|---:|---:|
| PPO: early versus late | +4.82% | +0.27% | −4.68% |
| Fitted Q: early versus late | +2.40% | +6.97% | +12.68% |

These comparisons hold orders fixed in 66 matched group periods, not the full three-period sample. Credit is limited to slots usable against subsequent recorded activity above baseline at the assumed rental rate. Positive is better for early reporting, relative to the original later bill **for that method**. Do not compare the percentages as if they were absolute costs. The PPO estimate after three months ranges from −3.07% to +3.93%. The six-month reversal is sensitive to how baseline activity is measured. Real contracts may charge extra or prohibit rollover entirely.

**What to request before funding expansion:** the contract register by site, residual slot entitlements, cancellation deadlines, hours with trained personnel present, outsourced activity, unfilled referrals and the invoice dates. Reconcile the apparent saving against work left outstanding and the cost to complete it. Confirm who gets the savings. In the full MRI replay nine of 34 groups paid more under early PPO, despite a lower aggregate bill.

[Contract and refitting tests](network_risk.md) · [Matched results](results/network_risk/sensitivity.csv) · [Fixed-rule comparison](results/scarcity/feed/cross_control.csv)

## 3. Can an analyst see the same thing in the accounts?

[RadNet's FY2025 annual filing, Item 7](https://www.sec.gov/Archives/edgar/data/790526/000162828026013337/rdnt-20251231.htm) illustrates the attribution problem. Imaging Center revenue grew from $1,792.3m to $1,988.2m. Total operating expenses rose faster. Subtracting those expenses from segment revenue gives a margin of 6.67% in 2024 and 4.75% in 2025. Yet rentals took a **smaller** share of revenue.

| Expense as a percentage of segment revenue | FY2024 | FY2025 | Change, percentage points |
|---|---:|---:|---:|
| Salaries and professional reading fees excluding share-based pay | 54.92 | 54.50 | −0.42 |
| Building and equipment rental | 6.78 | 6.43 | −0.35 |
| Share-based compensation | 1.50 | 2.25 | +0.75 |
| Medical supplies | 5.76 | 6.34 | +0.59 |
| Other operating expenses | 16.96 | 17.87 | +0.91 |
| Depreciation and amortisation | 7.09 | 6.86 | −0.24 |
| Lease abandonment and disposal losses | 0.26 | 0.92 | +0.66 |
| Severance | 0.06 | 0.09 | +0.03 |
| **Total operating expenses** | **93.33** | **95.25** | **+1.92** |

Rows round separately. The rental line includes buildings and equipment; it is not the simulated price of a scan slot. Revenue includes acquisitions and changes in procedure mix. A useful follow-up is to separate the productivity of existing staffed centres from acquired volumes and non-recurring expenses. The filing does not establish that the simulated mechanism occurred.

## 4. Who happened to report first?

For five US hospital operators, only 30 of 66 eligible company quarters allowed a peer update under the filing-date rule. On those 30, own-history labour-share error averaged 0.834 percentage points. Hindsight gave 0.780. Restricting the update to timely filings gave **0.918**. Community Health Systems appeared in 25 of the 30 updates. With the same number of peers chosen from all possible subsets after the event, error was 0.834. The calendar changed both how many peers were available and which operators represented the sector.

The difference between timely and own-history errors is uncertain. The estimates do not justify a long or short position. A prospective test would timestamp first public releases, record same-centre staffing and utilisation before the cut-off, and compare with date-matched analyst expectations on new quarters. The test fails commercially if the data arrive after the order or forecast can change, or if the incremental benefit cannot cover the fee.

[Release dates and company example](analyst_test.md) · [Forecast comparisons](results/analyst_test/scores.csv)
