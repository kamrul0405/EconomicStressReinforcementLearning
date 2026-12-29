# Financially informed private operator extension (29 December 2026)

The original England regional-service experiments are retained. This new
exploratory task asks how prioritising discounted incremental capital returns
changes the service balance when activity shifts from a public-system proxy
to a listed diagnostic operator's modality mix. RadNet (NASDAQ: RDNT)
publicly reports procedure counts and modality payment shares in earnings
releases filed with the SEC. Four common modalities are retained: MRI, CT,
ultrasound and mammography. Counts include wholly owned and JV centres.
The 2026 Q3 CT value is cross-checked against the 10-Q (2026-09-30). No
patient data or actual asset-level economics are reported. We do not divide
consolidated revenue by JV-inclusive procedures as if it were unit revenue.

Fixed before evaluation: normalise 2024 four-modality mean quarterly
procedure counts to a stylised 400 appointments. Derive dimensionless
payment-intensity scenario weights from FY2024 published payment shares
divided by selected 2024 procedure shares, normalised to a volume-weighted
mean of one. Scope of payments and counts is not documented as identical;
these weights are illustrative proxies, NOT measured reimbursement, unit
margin or cash flow. Costs and capacity ratios in the JSON are assumptions.
Use synthetic 20-quarter training shocks with those parameters. Two
otherwise matched shared-feature clipped PPO objectives use the same
effective cost (price/intensity) representation for action features, and
the actual synthetic price for physical purchases. The finance reward is
the incremental weighted procedures above no investment, multiplied by an
assumed 0.12 capital units per weighted procedure, discounted to the
start of the quarter, less 3 capital units spent; divide by budget.
The balanced objective additionally rewards 0.5 x minimum service-type
fulfilment. Use 200 updates x 256 paths x 20 steps across five paired seeds
per objective (10.24 million transitions), following the previous clipped
PPO gradient/critic implementation except gamma is the quarterly discount
factor at 8% annual. No cost-free capital or salvage value is assumed.
Train using synthetic shocks only; historical replay never tunes policies.

Compare the two finance PPOs with nominal neural PPO and minimum PPO,
priority, equal, and price-aware financial LP (four-quarter nominal
recourse). LP forecasts from nominal training calibration; no future
realised demand/prices. All have the same forced spend (no-investment
is accounting comparator only), installation lag and feasible share ratio.
Report 256 fresh paired paths, synthetic nominal, capex inflation +25%,
contribution compression -25%, and chronological RadNet workload factors
from Q1 2025 observed to Q3 2026, with six realised service quarters
Q2 2025-Q3 2026, final three independently reported as a calendar block.
This is retrospective workload replay, not a real-time investment forecast.
The six-quarter PV cannot be compared numerically with the 20-quarter PV
without acknowledging horizon. Report service rates and NPV in synthetic
capital units, plus hurdle contribution per weighted additional procedure
and sensitivity to assumptions (0.06-0.24 capital units, 4-16% discount).
No recommendation to invest in RadNet, estimation of its NPV, or clinical
claim. Crossed seed/path bootstrap with fixed disclosed history. Explain
priority/planner trade-offs regardless of outcome.

