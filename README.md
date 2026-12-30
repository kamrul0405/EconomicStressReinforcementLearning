# The Hidden Economics of Survival
**Reinforcement Learning and the Redistribution of Value in Healthcare Markets**

EconomicStressReinforcementLearning studies whether displaced healthcare demand translates into financial value, and how investment decisions change when capacity, demand persistence and funding are constrained. The original EquityPPO work remains in the historical main branch.

## What the evidence shows

- **Historical audit:** 61,006 acute hospital-year records, 89 matched closure events and 210 matched pairs. Nearby facilities experienced greater relative discharge growth, but the margin effect was uncertain and pre-trends differed. Simple neighbourhood financial distress did not improve out-of-time margin forecasts.
- **Controlled decision model:** a capacity-aware clipped PPO policy achieved 8.68% more simulated incremental NPV than its capacity-masked comparator, attaining 99.65% of exact model-aware DP. Under specified persistent, high-pressure conditions, the smaller initial workload recipient was the preferred expansion in 24/27 economic sensitivity combinations.
- **Adaptivity and financing:** among 8,505 feasible fixed plans, full PPO improves simulated NPV by 8.07% under persistent demand. Yet in the high-pressure persistent setting, a 0.10 reserve leaves the same positive-NPV policy underfunded on 93.3% of model-weighted paths. A reserve-constrained exact control identifies feasible investment schedules. This is simulated project liquidity, not measured default risk.
- **Listed operators:** a filing-date next-quarter margin test across 58 issuer-quarters shows no reliable incremental forecasting benefit from labour, capex and cash-flow variables.
- **Independent external transfer:** UK NHS bed-occupancy and workload scale (11,087 trust-quarter observations) produced out-of-domain failure of the frozen US-trained policy. Recalibration recovered near-optimal model value, still negative at the assumed costs. No real investment return, actionable trading alpha, enterprise value or causal healthcare benefit is established.

[Detailed research methods, assumptions, provenance, attribution and reproducibility](research/distress/README.md)

![Financial allocation and receiver value](research/distress/figures/redistribution.png)

![Funding feasibility and path risk](research/distress/figures/liquidity_risk.png)

![International transfer](research/distress/figures/transfer.png)

## Reproduce

Install the pinned original benchmark environment with the root requirements.txt. Install the research environment documented in research/distress/requirements.txt (separate virtual environments are recommended). Replay the inherited 131,072-step benchmark from the repository root with python research/distress/verify_baseline.py. Training commands are in the research README. Then, from research/distress, run python verify_models.py and python verify_nhs.py for offline reconstruction of frozen policy evidence, including the independent NHS recalibration. Rebuild the empirical analysis using the pinned-source manifests and public dataset download procedure in the research README. Run python adaptive_value.py and python liquidity_risk.py for exhaustive fixed-plan and funding controls. The SEC filing test is documented in the research README. Generate research figures via the linked scripts.

The focused coursework supplementary archive contains the required source-reproduction materials and this branch's research folder, matching the named commit; older unrelated EquityPPO experiments remain in the repository for historical continuity. Full public source datasets are not redistributed. The private manuscript must not be published before marking. Consult the detailed README for accurate AI/tool acknowledgement and inherited-code attribution.

[Earlier EquityPPO research and historical README](docs/prior-equityppo-readme.md)
