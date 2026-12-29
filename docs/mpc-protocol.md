# Exploratory receding-horizon benchmark (29 December 2026)

The previous one-step comparator used today's noisy demand as a forecast of
tomorrow's demand. Here the simulator generates independent lognormal shocks
each quarter, so a comparator using the nominal demand trajectory provides a
more appropriate reference. A four-quarter receding-horizon linear program
(MPC) tests whether planning ahead improves on taking one decision at a time.

Before evaluating the new bank, specify:
- 128 previously unused matched shock paths per scenario, starting at 91000.
- The same four scenarios as the decision audit; all frozen PPO actors,
  priority, the observed-demand one-step controls and nominal-forecast LP
  controls with horizons 1 and 4 and minimum-access weights 0 and 0.25.
- All planners know the current capital budget, depreciation and observed
  capacity/current price. Nominal baseline demand trends and future regional
  price medians are fixed at the original training calibration; future shocks
  and shifted scenario demand parameters are hidden. Future investment uses
  the nominal median price; current investment uses the observed price.
- Maximise discounted cumulative coverage plus weight times minimum service
  rate (discount 0.99) with the same per-quarter budget and bounded softmax
  spend ratio. Truncate at the final quarter. Apply only the first decision.
- Report all scenarios, metrics, paired differences to corresponding horizon-1
  controls and frozen PPO, including paired shock bootstrap intervals and
  crossed training-seed/shock bootstrap for PPO. No parameter selection or
  retraining on the bank. The planning result is a deterministic-forecast
  benchmark, not the stochastic optimal policy or a forecast of actual NHS
  outcomes.

