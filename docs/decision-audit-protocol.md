# Decision audit: a price-aware one-step benchmark and uncertainty

This exploratory extension was specified before computing its new comparisons.
It asks whether a frozen learned policy adds value beyond a transparent, exact
one-step allocation optimizer in the same simulated system. It also checks
how much the previous chronological results depend on the five training seeds
and the finite bank of shocks. No models are selected or retrained on these
comparisons.

## Comparator

At each decision, retain the observed capacity, price and demand. Forecast
next-quarter demand by multiplying observed demand by nominal growth; the
forecast uses no realised future shock. Choose regional spending to maximise
forecast coverage plus 0.25 times minimum regional access. For a second
control use coverage alone. Both objectives are monotone in served quantities;
linear inequalities constrain served quantity by forecast demand and available
capacity, so the positive coverage term makes these bounds tight. Spend the
same entire budget, impose the original feasible spending ratio (maximum to
minimum at most exp(4)), and convert spending to the original bounded action
coordinates. This is a linear programme rather than an oracle or a future
planner. It is optimal for its stated one-step forecast, not the full horizon.

## Comparisons and inference

Use all five frozen actors in each existing group (standard, range,
randomised range, minimum access), the previous priority rule, and both
new optimizers. The independent synthetic bank is fixed at paths
88000--88255 under four prespecified scenarios (config). Compare all
groups on the same realised shocks and simulator constraints. Report coverage,
range of regional access, minimum access, appointments and low-access quarters.
The primary descriptive comparison is minimum-objective PPO versus the
minimum-objective LP; standard PPO versus the coverage LP is the secondary
comparison. All scenarios and metrics will be shown, including negative results.

Keep the chronological data panels fixed: they overlap and are not an
independent sample of regions. For the existing 2025--26 replay, pair
policy contrasts across both training seeds and the common shock bank;
resample both axes independently, maintaining the pairing and shared shocks
across the fixed panels. Compare this crossed bootstrap sensitivity interval
with the original conditional seed t-interval; report leave-one-seed-out
ranges. Only five training seeds exist, so bootstrap percentiles are
diagnostic measures, not calibrated clinical or population confidence intervals.
No claim of real-world validation, significance after multiplicity correction,
or multi-period optimality.

Implementation will use the saved NumPy actors and SciPy linear programming;
the extension can be re-run without torch or GPU. Original evidence and
coursework at 2ba48f2 are not overwritten.
