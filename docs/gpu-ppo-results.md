# Longer clipped PPO: independent GPU rollout implementation

The separate shared-feature trainer completed ten fits using the NVIDIA
GeForce RTX 5070 Laptop GPU via OpenCL for complete episodic rollouts,
and CPU NumPy for the six analytic policy gradients and the ridge critic.
Each fit completed 400 updates, 256 trajectories per update, with 20 steps
per trajectory: **2,048,000 transitions per actor, 20,480,000 total**.
Each objective uses five paired seeds. Unlike the preceding CEM search,
these are actual on-policy PPO clipped-surrogate updates. We preserve
the prior CleanRL implementation and results unchanged.

The exact stochastic rollout was cross-checked against the CPU reference
in four scenarios using identical shocks and action noise, and the
deterministic rollout against the original simulator. Analytic gradients
agree with finite differences away from clipping discontinuities. The fixed
128-path validation bank was not used to select checkpoints. Both objectives
improved rapidly in validation score and subsequently flattened; this does
not prove global convergence. The final update, not best validation score,
is the primary result. All ten parameter checkpoints and 210 diagnostic
rows are saved. Every validation calculation is CPU replayable.

## Held-out findings

A separate bank of 512 new matched paths for each of four scenarios tests
41 distinct policies (20 original PPO, ten CEM, ten long shared-policy
PPO, one priority rule), giving 83,968 distinct policy/scenario/path
trajectories.

At nominal prices, minimum-access shared PPO versus coverage-only shared
PPO reduced the regional gap by 16.72 pp (crossed bootstrap 95% interval
16.53 to 16.88), increased minimum access by 11.39 pp (11.30 to 11.46),
and cost 0.99 pp coverage (0.93 to 1.05). The upper coverage-cost bound is
above the original one-point criterion; this exploratory new protocol does
not establish the primary prespecified PPO hypothesis.

Compared with the earlier minimum-access neural PPO, at widened regional
prices, shared PPO narrowed the gap by 5.00 pp (1.27 to 8.73) and raised
minimum access by 2.33 pp (0.26 to 4.36), but its coverage difference
was -0.46 pp (-1.03 to +0.11). Nominal minimum-access PPO vs CEM gave
0.46 pp gap reduction (0.07 to 0.85) at 0.062 pp coverage cost
(0.013 to 0.110); minimum access difference +0.10 pp (-0.09 to +0.28).
Under the price shift, the corresponding CEM comparisons were gap
reduction 3.62 pp (2.37 to 4.71), minimum gain 1.65 pp (1.06 to 2.20),
coverage cost 0.61 pp (0.39 to 0.81). In all four scenarios, the priority
rule still obtained a lower gap and higher minimum access than the new
minimum PPO, at lower system coverage.

These findings show that reward and representation can materially change
the trade-off; they do not establish superiority of one learning algorithm.
Different budgets, stochastic exploration, discounting and optimisation
preclude attributing differences solely to the PPO update. All six
registered contrast directions and five metrics are reported as registered; the
bootstrap conditions on the simulated scenarios and five fitted seeds.
The extra fits use a deliberately small parametric actor to permit direct
comparison to CEM; they do not replace the main two-layer CleanRL actors.
No real financial, capacity or clinical effectiveness claim is warranted.

