# Fresh-seed reproduction and a price-aware no-information comparator

## Why another experiment?

A report can change a capacity purchase. However, the original comparator did not change its decisions after seeing a new quote. A more credible buyer might reconsider the exact same purchase options without paying for a report. We therefore repeat the two-arm US PPO experiment on five additional seeds and compare both groups of learned policies against an equally flexible, price-aware buyer who cannot see the early report.

### Fresh GPU training

Ten new categorical PPO fits were run on an NVIDIA GeForce RTX 5070 Laptop GPU. Seeds 126, 147, 168, 189 and 210 were paired for delayed disclosure and early B disclosure. The existing implementation (`closure_ppo_gpu.py`) is unchanged. Both arms see the same full occupancy profile from year two and are trained on the same economic setting. The 274 updates, 8,190 rollout paths per update, start-state sampling, actor/critic updates and observation mapping were unchanged. Training accrued **78,542,100 active transitions** across the ten fits. The expensive rollout sampling uses OpenCL; exact categorical gradient updates are on the CPU. The saved device metadata records measured kernel time and elapsed time rather than implying the whole training loop is on GPU.

This is a held-out random-seed reproduction, not a newly sampled hospital or a held-out economic calibration.

### Matched policy menu

Before the first purchase, the buyer may select one of three immutable complete policy branches:

1. Follow delayed PPO throughout.
2. Use early PPO's first action for low B occupancy; then use that PPO controller with the actual profile from year two.
3. Use early PPO's first action for high B occupancy; then use that PPO controller with the actual profile from year two.

The two early branches are not retrained. The delayed branch is included for both buyers.
- **Real report menu:** both the posted investment price and the actual early B label are known (the true A label remains hidden).
- **No-report menu:** the posted price is known, but neither occupancy label is known. The buyer may choose either early branch with exactly the same fallback option.

The branch stays fixed until the episode ends. Both repeat this selection conditional on the observed persistence category. The no-report buyer must choose the same branch for all four profiles in each category; the true-report buyer can choose a different branch for each B label. Both require the predicted six-year discounted service to be at least that of delayed PPO in every context consistent with the observation. Among feasible branches, they choose highest mean predicted NPV, defaulting to delayed on ties within 1e-9. Neither sees unseen true spare deployability or emergency costs. Screening uses base values for those two parameters and the available quote for the immediate expansion cost.

Allowing the informed buyer to choose either early branch for either report is intentional: information need not compel a purchase. The two feasible menus have the same branches, and the less-informed option is feasible for the more-informed buyer in the screening model. We verify that mathematical inequality for every calibration price. In the stress settings, it need not hold for realised NPV. The earlier "matched_only" rule is also replayed for continuity; it may use delayed PPO or only the early branch corresponding to the actual report.

## Results

All NPV amounts below exclude the report purchase fee and use the model's normalisation; service means are over equally weighted seed-specific pooled fulfilment ratios.

| US base case | Original five seeds: NPV | Original service | New five: NPV | New service |
|---|---:|---:|---:|---:|
| Delayed PPO | 0.061638 | 91.42% | 0.061402 | 90.97% |
| Early B, unguarded | 0.063804 | 90.96% | 0.063698 | 90.65% |
| No-report menu | 0.061638 | 91.42% | 0.061758 | 91.33% |
| Real report menu | 0.062659 | 92.13% | 0.062916 | 91.57% |

The early report plus a service floor adds 0.001021 versus the matched menu without a report in the original five seeds and 0.001158 in the fresh five. The gain is positive for every seed. The fresh group includes one delayed controller with lower financial performance (seed 189's NPV is 0.060103); its incremental report gain is 0.001917, compared with 0.000944--0.001042 for the other four. The new-group result is not evidence that the exact upper bound has changed or that the larger sample size of learned scenarios improves report value.

### Does that incremental gain survive uncertain costs?

Without retraining, evaluate all five policies on the previously used 64-setting US stress design. It combines four deployability fractions, four emergency cost levels and four capital price levels. Every scenario receives equal weight, not a probability of actual future economics.

| Guarded PPO variant | Mean gain vs delayed, original | Mean gain vs delayed, fresh | Worst seed-average gain over settings, original | Worst seed-average gain over settings, fresh |
|---|---:|---:|---:|---:|
| Real report menu | +0.002233 | +0.003753 | -0.005858 | -0.006165 |
| No-report menu | +0.002594 | +0.003807 | -0.013317 | -0.014029 |
| Incremental real report | -0.000361 | -0.000053 | -- | -- |

The real report outperforms the no-report menu in 36/64 settings with the original seed set and 34/64 with fresh seeds. Both menus match or exceed the comparator's context service levels in all 640 seed-setting pairs. That is an empirical result in this sensitivity grid, not an ex-ante safety guarantee under other economics. By contrast the unguarded early policy has at least one context service loss in 448/640 seed-setting pairs across both sets.

The value of the early report depends on the alternative being considered: while the report has positive base-case value, the more flexible no-report buyer broadly matches its mean value before any reporting fee. The real-report menu reduces worst seed-average losses relative to the fixed delayed policy, but an investor cannot infer a positive broad-market return. This comparison uses a small branch library and a fixed delayed comparator, not fully re-optimised price-aware dynamic programming.

### The physical capacity condition

Break the inherited stress grid into four blocks of 16 settings with the same deployable spare fraction; average the net value of real minus no report. Report also the number of settings with positive seed-average difference. This fraction describes how much nominal spare capacity can practically be deployed (it is not a measured hospital-wide vacancy percentage).

| Deployable spare fraction | Original mean difference | Fresh mean difference | Original positive settings | Fresh positive settings |
|---|---:|---:|---:|---:|
| 0.040 | -0.003771 | -0.002315 | 0/16 | 2/16 |
| 0.075 | -0.002046 | -0.000959 | 4/16 | 5/16 |
| 0.150 | +0.001945 | +0.001146 | 16/16 | 14/16 |
| 0.250 | +0.002427 | +0.001915 | 16/16 | 13/16 |

All ten seeds agree on the sign of the mean effect within each block. At low deployability, the blind buyer's menu outperforms the informed buyer on average; more information does not compensate for a poorly calibrated model of feasible capacity. The residual value of true information is positive when more spare capacity is deployable. At 0.25, this is principally **loss mitigation** relative to the delayed comparator: original mean NPV gains are -0.000764 (informed) and -0.003191 (blind); fresh gains are -0.000919 and -0.002834. The observed pattern holds across the fresh and original seed sets, but the grid is inherited, the partition is retrospective, and the model produces these effects from four physical-capacity settings rather than independent observations. The apparent transition between 0.075 and 0.15 cannot be treated as a precise threshold or clinical recommendation. Do not interpret the increasing incremental value as an increase in absolute value generated by a report; the no-report policy's losses are larger at high deployability.

## Verification and limitations

Run:

```
python robustness25.py --verify
```

from `research/distress`. No GPU or network is needed for replay. All 20 original/fresh policy and logits archives are checked for observational identity, valid highest-scoring actions, transition totals and exact cash replay against the saved training trace. Forward probability propagation checks that the matched menu policy uses only allowed initial information and follows feasible paths. The saved 3,250 rows (65 scenarios × 10 seeds × 5 policies), and all recorded selection decisions, are regenerated and compared numerically.

The four new ground-condition blocks are an exploratory analysis, not an independently validated subgroup effect or an offer-price estimate. A fee must be paid even when the early report induces no action. In particular, quote-only screening does not know the actual emergency rates or deployability, and would not necessarily preserve service under a different demand distribution or clinical constraints. These findings are about simulated workload and financial contribution, not individual patient health or an investable equity signal.

`--train` runs missing paired fits, retains existing checkpoints to avoid accidental overwrites, and then regenerates replay results. It requires the existing OpenCL setup and NVIDIA GPU. `training.json` reflects the initial ten-fit run; future partial resume timing is not directly comparable.

