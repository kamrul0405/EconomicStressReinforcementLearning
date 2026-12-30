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

## Marker quickstart (CPU replay)
The primary reproduced published result is PPO-Clip on InvertedPendulum from Schulman et al. (2017), implemented by CleanRL at **fe8d8a03c41a7ef5b523e2e354bd01c363e786bb**. The principal comparison in the new categorical healthcare MDP changes only the occupancy observation; exact DP controls, stress tests, transfer and Monte Carlo interrogate the same learned policies. These are not separate claimed algorithmic contributions.

From the repository root, use a Python 3.11 environment and install the appropriate pinned requirements. For the legacy continuous-control benchmark install root requirements.txt; for the healthcare experiment use research/distress/requirements.txt. Then:
- `python research/distress/verify_baseline.py` replays the saved original benchmark logs and planned source comparison.
- From research/distress, `python verify_models.py`, `python verify_nhs.py` and `python verify_economic_uncertainty.py` reevaluate saved learned policies; OpenCL imports but no GPU context is needed.
- `python adaptive_value.py`, `python liquidity_risk.py`, `python monte_carlo_stress.py`, `python lab_style_diagnostics.py` reproduce exact plan/finance and sampled risk/diagnostic outputs. The source snapshots and data-derived tables in the supplementary ZIP allow local replay.
- `python filing_forecast.py data/sec_facts` reproduces the SEC filing-vintage forecast from the compressed snapshot in the supplementary ZIP. Download sources and verify their hashes following research/distress/README.md if rerunning empirical analyses from raw public data.

Figure regeneration map (vector PDF outputs):
| Figure | File | Script |
| --- | --- | --- |
| Historical evidence/forecast | empirical.pdf | figures.py |
| Conditional mechanism | network_mechanism.pdf | mechanism_figures.py |
| Source benchmark | replication.pdf | root scripts/journal.py, verify_baseline.py |
| Event dynamics | event_dynamics.pdf | mechanism_figures.py |
| Accounting conversion | investment_conversion.pdf | figure_investment_indicators.py |
| Paired learning and information | learning_v2.pdf | lab_style_diagnostics.py |
| Return and service | redistribution.pdf | figures.py |
| Funding feasibility | liquidity_risk.pdf | figure_liquidity.py |
| Transfer | transfer.pdf | figure_transfer.py |
| Service-weight frontier | service_frontier.pdf | mechanism_figures.py |
| Monte Carlo paths | monte_carlo_paths.pdf | figure_monte_carlo.py |
| Routing signal reliability | route_signal_compact.pdf | figure_route_signal.py |
Supplementary visualisations include lab_performance_profile.pdf, monte_carlo_risk.pdf, adaptive_value.pdf and routing_surface.pdf, with the corresponding data and scripts documented in research/distress/README.md. All plotted comparisons are generated from saved computational results; the paper is private until marked.

Listed-operator underwriting extension: [reported cash conversion, refinancing sensitivity and timestamped cash forecast](research/distress/README.md#listed-healthcare-underwriting-cash-conversion-and-refinancing-sensitivity).

## Referral validation, reliability and transactions (additional marker replay)
- From research/distress, `python routing_uncertainty.py --verify`, `python route_signal.py --verify`, `python route_noise.py --verify` replay frozen routing/economic uncertainty and noisy-observation experiments without new GPU training. `python figure_route_signal.py` regenerates Figure 12 (route_signal_compact.pdf) and detailed Figure route_signal_full.pdf. Prior economic uncertainty scatter remains in supplement; Table 7 retains those results.
- `python imed_underwriting.py` replays normalized illustrative I-MED cash sensitivities. `python fetch_hsa.py data` fetches 10 independently checksummed official aggregate HSA inputs; after pinned cost reports and `python pilot.py` (see detailed README), `python empirical_routing.py data` reproduces the catchment analysis. `python figure_routing_imed.py` renders the empirical catchment, routing stress and transaction figures; these supplement the 12-page paper.
