# Decompose capital optionality and quantify the opportunity cost of regime error

The underlying economics, actions, cash-flow timing, budgets and marginal
stationary distribution from the original timing experiment are unchanged.
The previous option value compared optional investment with forced early
deployment; that conflates delaying expenditures with abandoning them.
Add a commitment constraint: spend exactly the same 5 nominal capital
units by the end of quarter 16, while freely choosing investment timing and
asset mix before the deadline. All policies including forced early
deployment must spend exactly 5; optional can spend less. At each state
permit only actions for which residual budget can be spent in remaining
quarters (MRI costs 2, CT 1, at most one purchase per quarter).
Optimal commitment DP shares transition law and info with optional and
early-forced DP. Difference commitment - early is value of timing and
modality reallocation at fixed spend; optional - commitment is additional
abandonment flexibility. Decompose each value contrast into PV incremental
cash contribution and PV capex, never credit unspent budget as income.
Exact expected values and independent paired trajectory audit.

Test a matched-budget model-free Double Q under commitment mask: same
exploring-start design, true rho observable, five seeds, 400 x 32768
active transitions, same optimizer, exploration, no model value supervision.
Synthetic starts must be feasible both from a hypothetical past and
for fulfilling remaining capital commitment. Deadline mask depending on
time and spend must be applied to behaviour and bootstrap. Policy evaluated
with exactly 5 nominal units committed; report learning vs exact commitment
planner and early forced schedule, not optional RL as an unfair benchmark.

Two additional exact analyses, no cherry-picked results: (i) all 3x3
combinations of assumed and actual persistence using both DP and learned
optional Double Q policy (context cue mismatch), and (ii) value function
over integer capital budgets 0..8 with same asset cashflows and horizon;
discrete marginal value per extra capital unit, not a continuous return
on capital. Generalise asset counts and masks only. Evaluate initial
states and stationary mixture. The prespecified identical snapshot
(t=1, MRI=0, CT=1, low regime) previously showed a sign switch in optimal
wait-minus-best-invest. Compute exact Q difference across a fixed grid
rho=0..1 and sign crossing, not extrapolated learned predictions. All
results exploratory and conditional on assumptions; do not read as actual
cost of capital or company valuation.
