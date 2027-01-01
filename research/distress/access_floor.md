# What is an earlier report worth if service must not fall?

When an early report changes an expansion decision, some of the apparent gain can come from accepting less work. The simulated US buyer would pay up to **0.002015** for B's early report rather than wait. Protecting expected service in every occupancy and persistence scenario cuts that ceiling to **0.001042**, a 48.3% reduction. At an illustrative price of 0.0015 per site, the decision changes from buying B's report to waiting. These are discounted model units, not dollars or market prices.

## A matched-service benchmark

Both occupancy reports are guaranteed from year two. Before year one, the hospital network sees neither report, A, B or both. Each package is chosen before learning the occupancy pair or demand persistence. A initially receives 60% of the displaced load and B receives 40%. Twelve equally weighted contexts combine four occupancy pairs with three known persistence levels. Actions, fees, timing, transition probabilities, the six-year horizon and discounting are unchanged from `audit_information.py`.

The comparator is the cash-maximising dynamic programme with neither report early (lowest action index breaks ties). For each package, maximise the mean discounted contribution net of investment costs. The information fee is excluded until packages are compared. Three constraints are tested separately:

- **Pooled:** expected discounted workload served across all contexts must match or exceed the comparator. Demand is policy-independent, so this is also a floor on the pooled fulfilment ratio.
- **Context:** meet that requirement separately for each of the 12 contexts. No gains in one context can offset losses in another.
- **Annual:** meet it for each of the 72 context and year combinations. Positive discount weights cancel within each year.

| US service requirement | Neither | A | B | Both | Fee range for B alone |
|---|---:|---:|---:|---:|---:|
| None | 0.061811 | 0.062169 | 0.063826 | 0.064364 | 0.000538 to 0.002015 |
| Pooled | 0.061811 | 0.062110 | 0.063551 | 0.064222 | 0.000672 to 0.001740 |
| Each context | 0.061811 | 0.062012 | 0.062853 | 0.063673 | 0.000820 to 0.001042 |
| Each context and year | 0.061811 | 0.062012 | 0.062853 | 0.063673 | 0.000820 to 0.001042 |

At a common reporting fee, B alone beats both if the fee exceeds the incremental value of adding A to B. It beats neither if the fee is below the value of B over waiting. Boundaries are ties. The range narrows by 85.0% when replacing the cash objective alone with the context floor. In two of the 27 US settings, the better single report changes from B to A. Eleven settings have a non-empty single-report range with the context floor, down from 14.

**Why pooling can mislead.** B's pooled optimum matches 91.32% network fulfilment but loses 6.26 percentage points when both occupancies are low and persistence is 0.5. Under the pooled constraint, if B has low occupancy at this persistence the policy waits with probability 0.833. The context floor instead preserves the comparator's immediate expansion at B. B's context-constrained policy serves 92.11% overall. This is an expectation within model scenarios, not a guarantee for every realised path, hospital, patient or condition.

**England is not a second demonstration of that trade-off.** Even the largest load (0.1151) is below one site's emergency cover limit (0.12). All feasible actions therefore serve all demand under this calibration. The floor cannot bind; the ranking remains A over B and all four net present values remain negative.

### How the constrained problem is solved

The linear programme uses a non-negative probability for each context, year, installed capacity, current demand and valid action. Outgoing probability sums to one in the initial state in each context. Each later state's mass is the previous state-action mass multiplied by the transition probabilities and summed over predecessors. First-action probabilities must agree across contexts with indistinguishable reports and the same persistence. From year two the full profile is known. The constraints use hidden contexts for evaluation, not as first-year policy inputs.

Each policy is recovered by normalising action mass in a state. Expected service constraints allow randomisation and can therefore give an upper bound for managers restricted to deterministic choices. In the US reference case B's context-constrained optimum is deterministic; the two-report comparator randomises in one state. These policies do not also impose the separate cash-buffer constraint. A valid service floor can still leave substantial unmet demand.

## What a trained policy can retain

For each of five seeds, compare an early proximal policy optimisation (PPO) controller with that seed's delayed controller. Before the first purchase, use the early controller only when (i) its mean six-year net present value rises across the contexts consistent with the observation and (ii) expected discounted service does not fall in any of those contexts. Otherwise use the delayed controller for the entire episode. This is a model-based check on two frozen policies. It has no access to the hidden occupancy at the decision, but needs a credible model to evaluate alternatives in advance.

| US case, mean over seeds | Net present value | Pooled service | Gain vs delayed |
|---|---:|---:|---:|
| Delayed PPO | 0.061638 | 91.42% | 0 |
| B early, unrestricted | 0.063804 | 90.96% | 0.002167 |
| B early, with fallback | 0.062659 | 92.13% | 0.001021 |

The fallback retains 47.1% of the unrestricted gain, calculated from unrounded values. Each seed earns more than its delayed counterpart before reporting costs. Service protection in this base case follows from the rule itself. The PPO comparator differs from the exact planner and its service floor is seed-specific.

### What survives a change in costs?

Keep the policies fixed across the existing 64 scenarios of deployable capacity, emergency cost and expansion price. First freeze the fallback at the base case. Then update only the expansion price in the screening calculation to the actual quote, keeping other assumptions at their original values. Compare with a sham report: an independent fair high or low B label, the same price-sensitive rule, and true occupancy once both reports become available. Both sham outcomes are integrated exactly. The sham has the same frequency of high and low labels but no capacity information in year one.

| B policy vs delayed PPO | Mean gain | Positive seed-average settings | Worst seed-average gain | Seed-setting pairs with any context loss in service |
|---|---:|---:|---:|---:|
| Frozen fallback | -0.000064 | 33 of 64 | -0.009938 | 0 of 320 |
| Fallback using quote | +0.001412 | 46 of 64 | -0.003626 | 0 of 320 |
| Quote with sham report | +0.000884 | 33 of 64 | -0.005280 | 176 of 320 |

The quote-sensitive policy beats its sham in only 34 of 64 settings on return. Its mean advantage over the sham is 0.000528, much smaller than the comparison with a fixed delayed controller. A buyer should therefore test a simpler change to procurement before paying for a faster feed. The most consistent difference here is service protection. The sham is a diagnostic, not an optimised price-aware alternative. The quoted-cost screen was developed after inspecting results on this grid. These are exploratory, equally weighted sensitivity tests, not independent predictions or estimates of investment returns. A reporting fee must still be deducted even when the fallback is used.

## Reproduce

From `research/distress`, using the local requirements and supplied results:

```
python access_floor.py --verify
```

Omit `--verify` to regenerate four CSVs under `results/access_floor`. No training or network connection is required. Inputs are the original calibration files, the exact timing table, frozen PPO policies and logits, and their replay table. The script checks the unrestricted solution against independent dynamic programming, verifies primal and dual feasibility and the optimality gap, reconstructs policies and propagates state probabilities, checks identical decisions for indistinguishable inputs and replays all 20 frozen controllers. Numeric verification compares optimal values rather than tie-dependent policies across linear solver versions.

- `frontier.csv`: 27 US settings plus the English base case, four disclosure packages and four constraint definitions. `worst_pp` is the minimum context difference in percentage points. `years_down` counts context-year losses. `mixed` counts reached decision states using multiple actions.
- `fees.csv`: upper and lower fee boundaries for the best single report. A zero width means there is no strict single-report interval. The illustrative fee column breaks ties by column order.
- `ppo.csv`: frozen US controller comparisons. `uses_early` counts contexts in which the early branch is used, not the number of reports paid for.
- `stress.csv`: 64 settings, five seeds, three variants. Returns are net of investment outlays but before reporting costs. Identical service results across certain price settings are expected because prices alone do not alter physical capacity.

