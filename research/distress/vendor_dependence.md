# Measure accuracy before the order closes

A staffing vendor can meet both a retrospective accuracy target and a delivery target while failing the investment decision. A buyer needs to know which reports were right *and* arrived before the capacity order became binding.

We replay the same frozen PPO and mean-reward DP policy branches used in the [selective parallel comparison](matched_start.md). In this price case the staged buyer orders B occupancy first whenever an investigation starts. It buys the staffing check only if the first report leaves the decision open. The joint comparator buys both reports together whenever the investigation could change the operating plan. A late staffing check is paid for but unavailable to the staged controller, which uses its established first-report-only fallback.

This is an exploratory sensitivity analysis, not an observed vendor dataset, new RL training or a reoptimised purchasing rule. Every setting has stable staffing, exact occupancy, equal report fees (0.00025 model units each), a balanced true staffing-class distribution and the original fixed service criterion. In the primary example the eventually audited staffing report is correct with probability 80% in either staffing class; its accuracy means whether it identifies usable spare capacity above or below 10%. The parallel order is assumed to arrive on time and receives the same eventual staffing label as the staged order when both are requested.

## Joint rather than marginal probabilities

Let q be eventual accuracy, p be on-time delivery and j the probability that a requested staffing report is both correct and on time. Keep q and p fixed. The feasible range is:

    max(0, q + p − 1) ≤ j ≤ min(q, p)

This follows from the probability of neither event being nonnegative and a joint event being no more likely than either constituent event. Independence corresponds to j = qp.

For q = 0.80 and p = 0.90, imagine 100 requested reports, each eventually checked against ground truth.

| Timing versus correctness | Both on time and correct | On time but wrong | Late but correct | Late and wrong |
|---|---:|---:|---:|---:|
| Independent | 72 | 18 | 8 | 2 |
| All late results would have been correct | 70 | 20 | 10 | 0 |
| All late results would have been wrong | 80 | 10 | 0 | 10 |

Thus the accuracy of reports available at the decision can range from 70/90 = 77.8% to 80/90 = 88.9%, although eventual accuracy is always 80%. These extreme cases bound joint probabilities for the specified delivery and correctness marginal rates. In this test the dependence on eventual correctness is the same within every price and true staffing class; other patterns, such as delays correlated with the true class, are separate stress tests.

For each seed and economic case, let T_C and T_W be the staged return if the staffing report would be correct or wrong and arrives in time. Likewise let L_C and L_W be the returns when that report misses the deadline. Each endpoint averages all occupancy and persistence contexts, including the unchanged outcomes of cases that never order the staffing report. The calculation enumerates the possible staffing labels; correctness is never given to the controller.

The staged return is

    j T_C + (q − j) L_C + (p − j) T_W + (1 − q − p + j) L_W.

Its net difference against selective parallel is affine in j. The code computes both feasible endpoints and the independent case. The eventual accuracy and on-time delivery rates are defined over staffing requests, not over all hypothetical reports or all investment decisions. Here, the decision to buy the staff check depends only on the first (occupancy) report. Its probability is independent of the latent correctness event. The same timing/correctness probabilities apply to requested reports across the whole grid. Cases without a second request contribute the same result to T_C, L_C, T_W and L_W.

## Comparing the same two headline targets

All figures below are **millionths of a model NPV unit**, not currency, ROI or forecast returns. Each method is compared with its own selective parallel alternative on the same 36 economic settings. Positive values favour staging.

| Eventually correct / on time | Learned PPO, independent | PPO, all late correct | PPO, all late wrong | DP, independent | DP, all late correct | DP, all late wrong |
|---|---:|---:|---:|---:|---:|---:|
| 80% / 80% | −30.9 | −201.7 | +652.2 | −24.8 | −278.2 | +989.0 |
| 80% / 90% | +34.5 | −50.9 | +376.1 | +36.2 | −90.5 | +543.1 |
| 80% / 95% | +67.3 | +24.6 | +238.1 | +66.7 | +3.4 | +320.2 |

At 90% on time, whether lateness removes correct or erroneous assessments can reverse the procurement choice. In the adverse 80% delivery case the staged rule also underperforms ordering neither (−18.8 and −104.5 millionths for PPO and DP respectively). More successful arrival is not always better when erroneous reports lead to costly decisions; here the branch selected after a timely wrong result earns less on average than the fallback. These are model outcomes, not evidence of a particular vendor's conduct.

In the original independent-delay calculation, the staged rule required on-time delivery in 84.7% of requests to match selective parallel. At 80% eventual accuracy, and when dependence on correctness is unknown, the crossover under the **adverse feasible timing-correctness dependence** is 93.4%. The separate DP menu moves from 84.1% to 94.8%. In both menus the adverse endpoint puts every late report among the correct reports in that delivery range. These bounds apply only to the simulated decisions and the particular dependence structure above. They do not guarantee any actual hospital's profits or access, and do not bound selective non-response associated with the underlying economic state.

A procurement committee should therefore ask the vendor for a joint log of delivery cut-offs, reports received before those cut-offs and ground-truth checks recorded afterwards. Separate headline success rates can conceal whether the right information arrives at the useful time. Audit both classes separately, and distinguish a report that arrives late from an eventual ground-truth assessment that is never obtained. This experiment does not assess the cost of such an audit, and a buyer who knows the dependence might choose a different plan.

## Replay

Run `python vendor_dependence.py --verify` from research/distress using the pinned research environment. No internet or training is required. Omit `--verify` to rebuild:

- [endpoints.csv](results/vendor_dependence/endpoints.csv): 396 paired economic/seed evaluations (360 PPO and 36 DP), with value, charges, service and request frequency under each correctness endpoint. `requests` counts joint purchases per decision, not reports ordered; in the staged price case these are precisely its second requests.
- [dependence.csv](results/vendor_dependence/dependence.csv): eight eventual-accuracy rates, four delivery rates and both feasible joint endpoints plus independence, evaluated for each menu. The accuracy conditioned on lateness is undefined at 100% delivery.
- [thresholds.csv](results/vendor_dependence/thresholds.csv): independent and adverse-dependence break-even delivery rates at 80% eventual accuracy. Losses are average differences between timely and fallback decisions, not per-report charges; both named endpoints pay the same fee.

Checks reconstruct every endpoint using true-class label probabilities independently of the original scoring function at 60%, 80% and 100% correctness, match all 396 previously archived timing cells, verify that the parallel screen chooses identical timely branches, and reconcile the earlier break-even rates. The two adverse-dependence cases are evaluated with frozen acquisition and action rules selected at 80% accuracy. The broader accuracy grid is transfer sensitivity, not a fresh policy fit.
