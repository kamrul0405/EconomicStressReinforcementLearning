# Independent learned and receding-horizon controls

## GPU training

On the NVIDIA GeForce RTX 5070 Laptop GPU (OpenCL platform NVIDIA CUDA,
driver 591.44), ten independent CEM fits evaluated 52,428,800 candidate-path
rollouts (1,048,576,000 simulated quarterly transitions). These are repeated
training evaluations, not independent episodes or the number of PPO updates.
The original CUDA PyTorch installation was blocked by Windows Application
Control; this experiment used a separately supported OpenCL implementation
without changing that policy. The frozen GPU actor outputs were tested on the
original CPU simulator before fitting and across all four held-out scenarios.
The fitting routine records device, training log and frozen coefficients.
We do not claim a speedup from device event timings alone.

The independent GPU-search holdout contains 31 distinct policies
(20 prior PPO actors, ten CEM actors, one priority rule) tested on 1,024
paired paths per scenario, totaling 126,976 distinct test trajectories.
All five metrics are available in the raw outcome cube.

At nominal conditions, minimum-access CEM vs coverage-only CEM reduced the
regional gap by 15.73 pp (crossed bootstrap 95% interval 15.61 to 15.86)
and improved minimum access by 11.06 pp (10.98 to 11.15), costing 0.96 pp
coverage (0.95 to 0.98). This is a new, exploratory control result, not a
confirmation of the prespecified PPO hypothesis. Relative to minimum-access
PPO, CEM coverage changed by +0.003 pp (-0.18 to +0.20), gap by -0.37 pp
(-1.68 to +0.57), minimum access by +0.37 pp (-0.18 to +1.16). Similar
performance does not establish equivalence. Across all four scenarios,
minimum CEM achieved more coverage than priority but yielded a wider gap
and lower minimum access. The coverage-only CEM improved coverage over
standard PPO in all scenarios at the expense of the worst-served region.
The price-disparity condition magnified this trade-off.

## Multi-step planning

A separate 128-path bank compared 20 frozen PPO actors and seven
deterministic policies in four scenarios (13,824 distinct trajectories).
A nominal-forecast four-quarter LP improved coverage relative to the
one-quarter matched minimum-access LP by 0.102 pp (0.086 to 0.118)
at nominal conditions and 0.048 pp (0.036 to 0.061) in the capital cut.
Under widened price disparities, the four-quarter planner improved coverage
by 0.038 pp (0.027 to 0.050) but worsened the regional gap by 0.098 pp
(0.055 to 0.142) and reduced minimum access by 0.046 pp (0.007 to 0.085).
The LP assumes a deterministic nominal trajectory, not knowledge of future
realised shocks. This is an exploratory sensitivity check, not a claim of
multi-period stochastic optimality.

All four scenarios, every metric and all prespecified contrasts are reported
in the CSVs and the evidence cubes. Results are conditional on this synthetic
simulator and five search/training seeds. Different training budgets and
policy classes prevent attributing differences solely to the learning
algorithm. Better real cost, capacity and workload calibration is required
before using any policy for actual investment decisions.

