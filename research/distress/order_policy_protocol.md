# Prespecified delay-aware ordering experiment

The previous timing analysis showed weak mean advantage for staged ordering when delays concentrate on costly projects, and the reverse-order certificate showed that a different first report can preserve decisions while changing missed-result losses. Their results are known. This experiment is explicitly a follow-up on the same finite model, not independent validation.

## Policies and information

Reuse the frozen eleven-branch menu, ten paired PPO controllers and separate exact-DP continuation benchmark. Each buyer knows construction quote and demand persistence, but not actual occupancy, staffing fraction, emergency-cover cost, future demand or whether the second report will arrive. Both report labels refer to conditions at commitment. Occupancy at B is exact; staffing is 80% sensitive and specific. Staffing stays stable throughout the simulated investment episode.

Fees are 0.00025 model NPV units per report, paid whether useful or late. A report ordered alone, the first report in a staged order, and both reports ordered simultaneously are always timely. Only the second staged request may be delayed; delayed results cannot affect the current decision. The actual event is independent of hidden conditions and labels within each test scenario. We assume it is known in calibration that the second requested result arrives on time with probability 90%.

Use the existing equally weighted calibration scenarios (usable fractions .055/.185, emergency rates .28/.42), twelve occupancy/persistence contexts and three quotes. The flexible no-report plan is the service floor, as in the preceding analysis. Select each one-/two-report response using the existing stricter screen which requires expected service at least as high as the same no-report plan for every compatible calibration case, including low-probability erroneous labels. A late second report falls back on the calibrated one-report response. Test that fallback and the timely response satisfy this calibration floor individually, not merely after averaging.

Six initial options are available:
1. Order neither.
2. Order only occupancy.
3. Order only staffing.
4. Order both simultaneously.
5. Order occupancy then optionally staffing.
6. Order staffing then optionally occupancy.

For stages, conditional on the first label and persistence, compute the expected gross advantage of the both-report response over the first-only response, under the calibration distribution. Buy the second precisely if this advantage multiplied by 0.90 exceeds its fee by more than 1e-9. The first report's cost is sunk at that point. Calculate expected net return for each initial option, per quote and persistence, including both fees and timely/late outcomes. Pick the maximum; ties within 1e-9 favour fewer purchases and then the fixed ordering above. Do not choose the initial order after seeing any realised label, test economic parameter or second-report delay.

## Comparators

- Flexible no report.
- Best fixed package (neither, B only, staffing only, both), selected on identical calibration using the existing strict floor.
- Selective simultaneous/parallel ordering (order both if the calibrated two-report plan differs from the no-report plan for any hypothetical label pair, otherwise neither).
- Original delay-unaware staging rule from the previous study, with identical late fallback.
- New calibration-selected delay-aware mixed policy, with the option to bypass staging entirely.

The first and second service requirements apply independently of whether reports arrive. At zero delay probability the stage purchase rule reconciles to the preceding calibration menu; at 90% delivery its optimal expected net value cannot be lower than that of any listed policy using the same feasible response set. This calibration property does not imply superiority on the withheld economic grid.

## Testing

Freeze all selected initial options, follow-up rules and operating plans. Use the same 36 non-calibration settings already used for earlier stress tests, with equal weights across quotes, emergency costs and deployability levels. Integrate over all twelve contexts, possible report labels and late outcomes exactly. Main results use the stated 90% on-time probability. Apply actual on-time probabilities 0, .8, .9 and 1.0 with no rerouting of orders. Evaluate both weighted and unweighted test economics; the prior-shift sensitivities weight actual high occupancy at B (independently of A) at .2 or .8 rather than .5 and true high staffed deployability at .25 or .75 rather than .5, independently of quote and emergency cost. Lower/higher deployability bins retain equal weights within their two original test levels. Report all nine combinations at 90% and all four delivery rates at nominal priors.

Show net return versus the no-report policy and the comparison policies, expected fees, share of discounted displaced workload served, and service losses relative to no report, both in expectation over delivery and conditional on the report outcome and delay wherever the event has positive probability. Record frequency of each initial option and the branch/arrival fallback rule. DP and PPO results must remain separately identifiable. Do not interpret differences between test weights as forecast probabilities or choose a rule on test performance. Retain downside and negative comparative results.
