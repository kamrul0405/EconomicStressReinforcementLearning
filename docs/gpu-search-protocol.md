# Exploratory GPU policy-search comparator

The PPO CUDA DLL is currently blocked by Windows Application Control.
This independent benchmark uses NVIDIA OpenCL on the RTX 5070, not the
blocked CUDA PyTorch runtime. It is not PPO training and does not modify
the existing 55 PPO fits.

A stationary shared-coefficient policy maps each regional observation to a
bounded action using five features: capacity shortfall fraction, relative
log price, relative log demand, shortfall times relative log price, and
squared positive shortfall. A tanh bounds the action; identical coefficients
are shared across four regions. This offers a stronger and more interpretable
learned control than a fixed priority heuristic.

Before fitting, fix five independent seeds and two reward weights (0 and
0.25 on minimum access). Use cross-entropy method (CEM): 512 candidates per
round, 20 rounds, top 10% elites, diagonal Gaussian search with coefficient
clipping and minimum standard deviation, updating mean and standard deviation.
Use 512 fixed training paths per seed (disjoint from all evaluation banks);
the best candidate seen on training returns is frozen. Each candidate is
evaluated on the identical training paths within its seed. GPU computes
the five path metrics; no surrogate or test-set optimisation.

Report held-out 1024 fresh common paths per scenario, all four audit scenarios,
against corresponding PPO, priority and the other CEM objective. Use paired
seed and shock intervals; compare a subset of GPU results against the
original CPU simulator before fitting, and compare all held-out CEM actors
to the CPU simulator. Training is synthetic and not a claim about clinical
effect, and different hypothesis classes and training budgets preclude a
fair sample-efficiency or algorithm-superiority claim.

