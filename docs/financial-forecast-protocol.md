# Point-in-time financial underwriting audit

This separate exploratory historical backcheck asks whether public operating
and capital-deployment indicators can help estimate subsequent company
financial disclosures; the RL allocation simulator does not predict
securities prices, enterprise value or actual financial results.

Use 12 first-vintage RadNet earnings releases from Q4 2023 through Q3 2026,
with SEC accession and the conservative EDGAR filing date (rather than a
misspelled press-release dateline). Revenue and issuer-adjusted EBITDA are
consolidated, rounded reported headline USD millions. Q3 2026 footprint (439) comes from the same-day SEC 10-Q, accepted 17:28; apply day-end cutoffs. Reported owned/operated
center count includes the network at the release; not time-weighted owned
capacity, and group revenue includes digital health and different JV scope.
First-vintage cumulative consolidated operating cash flow, property/equipment
cash purchase and imaging/other acquisition cash spend are transcribed in
USD thousands. Derive quarterly flows by within-year differencing; changes
in reported definitions/revisions may affect comparability. Gross cash
equipment purchases are not management-defined segment net capex, and cash
acquisition amounts omit noncash consideration.

Hold out 2025Q1 to 2026Q3 as seven sequential release-to-release nowcasts.
At each target, cut off all inputs at previous quarterly filing date,
sometimes after start of target quarter but before its results release.
Compare (1) unchanged prior-year same-quarter revenue/EBITDA (seasonal),
(2) latest observed year-on-year revenue/EBITDA growth times prior-year
seasonal value, and (3) an analyst footprint/productivity bridge. For (3)
estimate reported center footprint from last count plus median last three
quarterly count changes. Estimate revenue per reported center from prior
year target-quarter level times median of last three *available* YoY
productivity ratios. Estimated revenue = footprint x productivity proxy.
EBITDA = forecast revenue x prior-year same-quarter group adjusted EBITDA
margin. Forecast gross cash capex = forecast revenue x trailing four-quarter
cash capex/revenue; OCF = forecast revenue x previous year's same-quarter
OCF/revenue; acquisition spend = trailing four-quarter median. Compare CFO
minus cash capex and CFO minus capex/acquisitions separately. These are
cash-availability measures, not standard unlevered FCF. Report $MAE, MAPE
for positive revenue/EBITDA/capex, cash-availability MAE and each error;
no fit/tuning on holdout and no significance claims from seven quarters.
No real-time historical strategy or data/earnings released after cutoff.
Pre-specified but designed retrospectively after the data were published.

Independently, compare each 2024/25 imaging-center management guidance
vintage with subsequent published fiscal-year result; 2026 actual remains
unreported on 29 December and must not be guessed. Compare management FCF
range midpoint versus EBITDA minus management capex and interest midpoint
bridge (not necessarily equal because ranges are not joint distributions).
Decompose 2024-25 realised change in management FCF into EBITDA, capex and
interest. Show reported consolidated CFO and spending after acquisitions
separately. Calculate latest management-guidance margin and illustrative
standalone segment EBITDA-times-assumed-multiple sensitivity: multiples
10/12/14x are scenarios, not verified market comps, enterprise or equity
valuation of RadNet; no recommendation. A Â±1 pp margin at constant midpoint
revenue quantifies operating valuation sensitivity. This is real disclosure-
based underwriting, not a proof of a policy's predicted stock return.
Lock the 2026Q4 mechanical forecast from Nov 9 vintage on 29 December before
results; when actual disclosed, compare untouched forecasts to actual.
