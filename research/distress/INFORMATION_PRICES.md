# The price of a second report

An empty bed tells a hospital something different from a roster. The first describes space. The second helps determine which patients can use it. The simulation tests the value of learning these facts before an order becomes binding.

## A purchase that changes only when both reports arrive

In the worked case the network expects 60% of new demand at A and 40% at B. Both hospitals disclose occupancy from the second year onwards. The network has the same construction quote and the same feasible actions in every comparison. Only the information available before the first order differs.

| Information before the order | First expansion in this example |
|---|---|
| Neither report | B |
| B has low occupancy | B |
| Staffing assessment indicates high usability | B |
| Both findings together | A |

The last row changes the case for expansion at B. Its existing spare capacity looks usable, freeing the first investment for A. The financial gain can come from avoiding overflow rather than attracting new patients. This example uses seed 21, construction cost 0.09 and demand persistence 0.9. It illustrates a decision, not the frequency of such switches. The staffing check is a noisy indicator of the usable share of spare capacity across both sites. It is not a direct observation of staff on a particular shift.

## What the service obligation changes

We evaluated the same information packages using ten pairs of frozen proximal policy optimisation (PPO) policies, five possible first actions and 36 economic settings distinct from the calibration points. The buyer chooses using a model, not the true future workload. From year two, the chosen trained policy reacts to workload and both sites' occupancy. For each row the comparison is with the corresponding buyer who can reconsider the purchase but sees no early reports.

| Minimum expected service | Occupancy alone | Staffing alone | Both | Both minus separate gains |
|---|---:|---:|---:|---:|
| No minimum | +0.915 | +1.282 | +1.722 | **−0.475** |
| Match the delayed policy | +0.095 | +0.132 | +0.762 | **+0.535** |
| Match a flexible buyer without reports | −0.072 | +0.007 | +0.583 | **+0.648** |

Values are thousandths of one simulated net present value unit, before fees. They are neither percentages nor dollars. The last column is calculated before rounding. Without a service obligation some of the information overlaps. With an obligation, one observation can make the other actionable. **The positive interaction does not mean that imposing the constraint made the hospital more profitable.** It changes which orders are available and the value of each report relative to that benchmark.

The primary comparison uses the delayed service standard. The two alternative standards are exploratory tests, added after seeing the main results. The sign change also appears with a planning-based continuation. This weakens any suggestion that the effect is a unique property of PPO.

## Pricing an imperfect check

For the rule designed for 80% staffing accuracy, keep the orders fixed and change the chance that the high/low assessment is correct. Conditional on a true situation, the expected value is a weighted average of the values after a correct and an incorrect report. The gain therefore varies linearly with the actual accuracy. A buyer who knew the true accuracy could optimise again; this is deliberately a test of an unchanged rule.

| Actual probability of a correct staffing label | Mean gain from both (model units) |
|---|---:|
| 60% | −0.000117 |
| 80% | +0.000762 |
| 100% | +0.001641 |

Before fees, the average gain crosses zero at 62.7%. An illustrative combined fee of 0.0005 moves the crossing to 74.0%; a fee of 0.001 moves it to 85.4%. None is an empirical quality target. In particular, the 91.9% occupancy-report threshold in the earlier timing test concerns a different signal and comparator.

Across the 36 settings, the primary combination did worse than buying neither in 12. At the stated 80% accuracy it preserved the delayed policy's service in the test but missed a stronger no-report alternative in at least one operating case in 21 of 360 seed–setting pairs. Changing the comparator eliminated those particular shortfalls but introduced others against the original policy. A minimum on expected network volume is not an individual guarantee.

## What an investor could check

Obtain the order dates, staffed shifts by specialty, transfer refusals, emergency outsourcing invoices and minimum contracted activity. Reconstruct which commitments could still have changed at each disclosure date. If the investment was unavoidable even without the report, its saving cannot be attributed to the report. If apparent savings arise from refusing work, price the cost of restoring the service commitment.

Annual payroll figures are a weak substitute for this information. On 8,102 US hospital transitions, adding employees per bed and their recent change to hospital history and occupancy did not improve the model's forecast of discharge growth. [Annual reporting test](operational_check.md). In England, [KH03 guidance, p. 5](https://www.england.nhs.uk/wp-content/uploads/sites/2/2021/06/KH03-Guidance-June-2021.pdf) already requires counted beds to be staffed. The unknown is whether capacity can be used for these referrals at the required time and specialty. A payroll ratio cannot validate that parameter.

## Reproduce

From research/distress in the pinned environment:

~~~text
python staff_value.py --verify
python information_prices.py --verify
python information_prices.py
~~~

The final command redraws the plot and writes prices.csv (equal-weight seed averages and conditional break-even points), scenarios.csv (36 setting averages) and interaction.csv (three service definitions) in results/information_prices. Each seed is averaged over the same scenarios. The graphic uses Times New Roman when available and STIXGeneral otherwise. Independent training starts are not independent hospital observations. For full details see [the original plan](staff_value_protocol.md), [decision and sensitivity checks](staff_value.md) and [greedy versus stochastic evaluation](stochastic_eval.md).

