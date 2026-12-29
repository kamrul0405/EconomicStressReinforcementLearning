# Matched-policy PPO with GPU rollouts

The main CleanRL replication remains unchanged. A separate implementation
trains the same five-coefficient shared policy architecture previously used
for GPU CEM, with actual clipped PPO gradient updates. This isolates policy
class more closely, although optimiser, stochastic exploration and training
budget still differ. CUDA PyTorch remains blocked by Windows; use OpenCL
RTX 5070 for simulator rollouts and NumPy for the small analytic gradient
and critic updates. No security changes.

Fixed before training: five paired seeds, two objectives (coverage and
coverage + 0.25 minimum access), 400 updates of 256 independent complete
20-quarter episodes each, 2,048,000 transitions per fit. Every rollout
draws fresh standard-normal shocks and latent Gaussian action noise using
a dedicated seed, shared across objectives at matching updates. Policy
means depend on five features identical to CEM; sample a diagonal Gaussian
with one learned shared log standard deviation, tanh transform actions
and retain the pre-tanh log density (the common Jacobian cancels in ratios).
Use GAE gamma 0.99/lambda 0.95, a ridge least-squares critic fit to discounted
returns, normalised advantages, four shuffled minibatch epochs with clipped
surrogate, Adam, gradient norm limit and linearly decreasing learning
rate. Bounds on mean coefficients are the same as CEM. Final update is
the primary result; validation records every 20 updates without selection.

Before fitting, compare stochastic GPU simulation with the existing CPU
implementation using the identical random shocks/noise, and check analytic
gradients against finite differences away from clip kinks. Frozen actors
are evaluated on the four prior audit scenarios, 512 new matched shock
paths per scenario starting at 220000, with the frozen original PPO groups,
CEM groups and priority rule. Compare final new clipped PPO against original
PPO, matched-policy CEM, priority and its other objective; crossed paired
seed and shock bootstrap (5000 draws), all scenarios retained. No selecting
a checkpoint or tuning on test data. Report fresh validation learning
curves and training device. This compares policies in a synthetic
simulator, not clinical performance, equivalence or algorithm superiority.

