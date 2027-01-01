# The minimum information needed to preserve an investment plan

The sequential buyer in the [signal attribution](signal_attribution.md) study ordered occupancy first. Was that the only way to obtain the same investments while spending less on reports? Not in this example. When the two reports are equally priced and timely, reversing their order preserves every investment and the reporting bill. It is the risk of a late second response, or a difference in price or expected outcome, that can distinguish the orders.

## An exact certificate

There are four possible outcomes for the pair of binary reports. For each known quote and demand persistence, and each of the ten PPO controller pairs, the two-report policy specifies a first action and continuation for each outcome. This gives 90 separate four-entry decision maps.

We enumerate every legal deterministic acquisition tree. A buyer may stop without a report, ask for occupancy first, or ask for staffing first. If it has asked a first question, its decision whether to order the second can depend only on that result. Two hypothetical outcomes that reach the same terminal node must prescribe the same plan; otherwise that tree is infeasible. We require exact reproduction on **all four hypothetical label pairs**. The certificate concerns information at commitment, not future information, and ignores delivery delays initially.

Of the 90 maps:

- In 18, all four entries specify the same no-report plan. No information is needed to reproduce it.
- In 72, three entries specify one plan and the fourth another. Sixty-two exceptions represent low occupancy and high staffing; ten represent high occupancy and low staffing. No tree with one question in every episode can distinguish these exceptions. Either first question can separate a homogeneous pair, at which point the buyer can stop, from a pair in which the second answer determines the plan.

We verify the same structure when identifying plans by complete reachable state/action probability masses for each known persistence, rather than branch IDs. We obtain it again if we care only about matching the first action. The distinguishing context is therefore not an arbitrary difference between two labels for an otherwise equivalent continuation.

Every constant map has nine feasible deterministic query structures (stop immediately or either first question followed by one of four second-purchase choices). Every nonconstant map has exactly four: two orders, each with the option of making an unnecessary second purchase after the homogeneous result. With positive equal report fees and balanced marginal label probabilities, there is one minimum-cost tree for each constant map and two tied minima for each nonconstant map. Both minimum trees pay for a first report and pay for a second in half the cases. Hence mean orders cannot fall below

    (18/90) × 0 + (72/90) × (1 + 1/2) = 1.2.

This proves the reported 40% reduction against buying two every time and 25% reduction against buying both only when the plan can change are sharp **within this exact-plan-reproduction problem**. It does not prove that the two-report plan maximises cash or service on unfamiliar hospitals, that a buyer with more possible actions could not find a better plan, or that the results generalise to other label structures.

## Which report should come first?

Write B* and S* for the labels of the exceptional pair, and let c_B and c_S be the current report prices. The cost of the two minimum exact trees in a nonconstant map is

    Occupancy first: c_B + P(B*) × c_S
    Staffing first:  c_S + P(S*) × c_B.

Occupancy first has lower or equal expected cost precisely when

    (1 − P(S*)) × c_B ≤ (1 − P(B*)) × c_S.

This relation uses only the marginal report probabilities; the two labels need not be independent. It concerns known prospective beliefs, not the actual unobserved staffing state.

When both report marginals are balanced, ordering the cheaper one first minimises fees; equal prices tie. The pooled minimum cost is 0.8 times the lower fee plus 0.4 times the higher fee. At c_B equal to twice c_S, the saving against matched-start parallel orders rises from 25% to 33⅓%; the cheaper staffing report goes first. With one free report, the maximum saving against parallel ordering at these balanced priors is 50%. The code also checks zero prices and other tied structures.

Asymmetric outcomes change which report is preferable. For example, assume known occupancy labels remain equally likely while high staffing reports occur with probability 0.20. At equal prices, staffing first is cheaper for the 62 exceptional maps requiring high staffing; occupancy first is cheaper for the other ten. Mean orders fall from 1.20 to 0.993, saving 37.9% against matched-start parallel orders. This is a hypothetical reweighting of binary labels; it does not estimate the actual prevalence of staffing conditions or select the order from realised test data. All possibilities must still have an exact response even if one is considered unlikely.

## Timing separates the tied trees

Both exact trees cost 0.000300 and reproduce the same gross investment value on the original, equally weighted grid when reports arrive on time. We initially ignored how long a buyer must wait for the second result. Suppose only the second assessment can miss the commitment date; it still incurs its fee, and the buyer uses its original calibrated plan based on the first result. Both parallel orders are assumed timely. There is no look-ahead to the missed result. In each order, the first report is still guaranteed to be timely. We freeze those fallbacks and deliberately do not redesign the operating plan for different delay probabilities.

| Report first | Loss if every second report arrives late | On-time rate needed to match parallel | Net gain at 90% on time | Late-service breaches (of 360 seed–setting pairs) |
|---|---:|---:|---:|---:|
| Occupancy | 0.000655 | 84.73% | +0.000035 | 0 |
| Staffing | 0.000576 | 82.64% | +0.000042 | 3 |

Both thresholds compare like-for-like selective parallel orders, not orders that include cases requiring no investigation. They assume independent misses at a common probability, with no fee refund. Ordering staffing first reduces the delayed-result financial loss, but no longer protects service against the no-report buyer in every case. The three breaches occur for seed 168, the middle quote (0.09) and usable capacity of 13%, across the three emergency rates. At that quote the break-even delivery rates are 90.92% (occupancy first) and 88.88% (staffing first). At 90% on-time delivery, the former loses 0.000012 against parallel while the latter gains 0.000012. Other order-specific costs and delivery distributions were not measured.

The financial interpretation is a narrower one than universal occupancy-first guidance. A purchaser should ask which initial result can eliminate the most subsequent information cost, which unresolved decisions are costly to defer, and what service is lost if the later result misses the deadline. An order that appears optimal at the quoted prices can be inferior once the fallback action matters.

## Reproduce

From `research/distress`, run `python branch_certificate.py --verify` to verify all five tables. Omit `--verify` to regenerate them. Existing PPO checkpoints, the two-report calibration and the 36 test settings are reused, so no GPU, internet connection or new training is required. The occupancy-first timing replay reconciles against the original cutoff experiment. This post-hoc analysis is not a new independent validation sample.

- [Cells](results/branch_certificate/cells.csv) describes the cardinality, exceptional labels and number of feasible tree structures of each map under all three equivalence definitions.
- [Exact trees](results/branch_certificate/exact_trees.csv) lists every feasible structure for each map and equivalence definition, including stopping and redundant purchases. String digits in the purchased column denote whether occupancy and staffing are bought in each label-pair outcome (00, 01, 10, 11).
- [Prices and priors](results/branch_certificate/prices_priors.csv) records the cheapest exact tree across all 90 maps for hypothetical prices and high-label probabilities. For equal-cost structures, ties prefer fewer expected purchases and then a fixed order: no information, occupancy first, staffing first.
- [Delay detail](results/branch_certificate/delay_detail.csv) and [delay summary](results/branch_certificate/delay_summary.csv) compare both orders, their frozen fallbacks, and the matched-start parallel alternative.
