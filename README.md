# The Hidden Economics of Survival
**Reinforcement Learning and the Redistribution of Value in Healthcare Markets**

This research branch investigates how the financial value of displaced healthcare workload depends on effective capacity and the ability to adapt. It extends the prior EquityPPO project without replacing its verified main branch.

## What the evidence shows

- **Historical audit:** 61,006 acute hospital-year records, 89 matched closure events and 210 matched pairs. Nearby facilities experienced greater relative discharge growth, but the margin effect was uncertain and pre-trends differed. Simple neighbourhood financial distress did not improve out-of-time margin forecasts.
- **Controlled decision model:** a capacity-aware clipped PPO policy achieved 8.68% more simulated incremental NPV than its capacity-masked comparator, attaining 99.65% of exact model-aware DP. Under specified persistent, high-pressure conditions, the smaller initial workload recipient was the preferred expansion in 24/27 economic sensitivity combinations.
- **Independent external transfer:** UK NHS bed-occupancy and workload scale (11,087 trust-quarter observations) produced out-of-domain failure of the frozen US-trained policy. Recalibration recovered near-optimal model value, still negative at the assumed costs. No real investment return, actionable trading alpha, enterprise value or causal healthcare benefit is established.

[Detailed research methods, assumptions, provenance, attribution and reproducibility](research/distress/README.md)

![Financial allocation and receiver value](research/distress/figures/redistribution.png)

![International transfer](research/distress/figures/transfer.png)

## Reproduce

Install the pinned original benchmark environment with the root requirements.txt. Install the research environment documented in research/distress/requirements.txt (separate virtual environments are recommended). Replay the inherited 131,072-step benchmark from the repository root with python research/distress/verify_baseline.py. Training commands are in the research README. Then, from research/distress, run python verify_models.py and python verify_nhs.py for offline reconstruction of frozen policy evidence, including the independent NHS recalibration. Rebuild the empirical analysis using the pinned-source manifests and public dataset download procedure in the research README. Generate the research figures with python figures.py and python figure_transfer.py.

The focused coursework supplementary archive contains the required source-reproduction materials and this branch's research folder, matching the named commit; older unrelated EquityPPO experiments remain in the repository for historical continuity. Full public source datasets are not redistributed. The private manuscript must not be published before marking. Consult the detailed README for accurate AI/tool acknowledgement and inherited-code attribution.

[Earlier EquityPPO research and historical README](docs/prior-equityppo-readme.md)
