# Does the staffing audit remain useful when rosters change?

Specification before running. v27 constant-staffing estimates and policy menus are known.

Freeze all v27 ablation choices (80% accurate initial audit) and test exactly the same 36 held-out settings, 12 occupancy/persistence profiles, 10 PPO seeds and independent dynamic-programming comparator. Keep the same construction quotes, emergency prices, observations, reward functions and report error assumptions. Report only the current initial staffing class, never subsequent staffing or demand. No re-screens, retraining or choice selection. Each policy gets the same staffing process and distribution. Occupancy, installed assets and demand evolve as previously assumed.

Replace the hidden static deployability fraction with one of four processes:
1. Original permanent staffing (retention=1, recovery of v27).
2. At every later annual decision retain the previous fraction with probability 0.5; otherwise redraw uniformly from the four original stress levels.
3. At every later annual decision redraw uniformly, independent of the audited initial fraction (retention=0).
4. A deterministic stress: swap each initial fraction for its opposite rank after the first year, then hold it. This preserves the marginal distribution but makes an initial staffing advantage temporary/negative.

The random resets and opposite-rank interventions preserve the equally weighted marginal staffing distribution, construction price and emergency-cost grid; only the temporal relationship with the initial audit changes. Conditional on initial fraction, exact expectation over the hidden staffing path is possible because post-initial policy actions cannot observe staffing. Same policy choices and future workload paths are used in all counterfactuals. This tests hidden-state drift, not forecast accuracy or real workforce transition probabilities.

Evaluate cash only and the strict floor against flexible no-report, plus the original delayed-controller floor as sensitivity. Primary: complementarity interaction and joint report gain versus corresponding flexible no-report, and service losses versus that same benchmark, measured across all test settings. Show expected service per context, as well as worst expected service for any possible initial report label. Do not equate expected service with an individual staffing-path guarantee. Preserve adverse results.
