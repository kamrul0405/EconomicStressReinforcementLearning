# Supplementary activity-pattern stress

Source: NHS England, [Monthly Diagnostics Data 2024â€“25](https://www.england.nhs.uk/statistics/statistical-work-areas/diagnostics-waiting-times-and-activity/monthly-diagnostics-waiting-times-and-activity/monthly-diagnostics-data-2024-25/), full monthly DM01 providerâ€“commissioner extracts, April 2024 to March 2025. Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). See [reuse terms](https://www.england.nhs.uk/terms-and-conditions-2/). No endorsement is implied. File URLs and ZIP checksums are in this directory. Use the period inside each archive to identify the correct month.

For each extract sum Total Activity over ECHOCARDIOGRAPHY rows and check the sum of the three component fields per row. Do not add Community Diagnostic Centre files, a subset. The source has no individual records. Rebuild with python scripts/echo.py paper/dm01 --fetch. Compare digests to the tagged CSV if source revisions change.

After the main protocol was fixed, add an exploratory paired perturbation. Divide each national quarterly count by the mean of the four totals, then repeat the factors on top of the simulated demand path five times. The first service quarter receives the Aprilâ€“June factor. The preceding decision has the Januaryâ€“March factor. Use the same seeds and base prices. This deliberately tests a small common load variation. Activity measures completed procedures. It does not measure unmet need, regional demand, prices, seasonality net of trend or patient outcomes. No parameters were fitted to NHS costs. The policy knows its time and current state, but does not observe future counts.

## Regional activity pattern extension

The same hash-verified full extracts also supply the regional workload perturbation. `data/icb_echo.csv` records 12 months for each of 42 commissioner-parent ICBs (504 aggregate rows), reconciled against the national total each month. Excluded blank or non-ICB parent entries account for the national-minus-ICB difference. The source licence and attribution above apply. Rebuild from the already downloaded archives with `python -m src.icb_workload --extract paper/dm01 --verify`. Details: [regional protocol](../docs/icb-protocol.md). No actual prices, capacity, need, clinical outcomes or personal information are used.

## Three-year forward replay

Use the 36 full provider–commissioner files via [2023–24](https://www.england.nhs.uk/statistics/statistical-work-areas/diagnostics-waiting-times-and-activity/monthly-diagnostics-waiting-times-and-activity/monthly-diagnostics-data-2023-24/), the 2024–25 source above, and [2025–26](https://www.england.nhs.uk/statistics/statistical-work-areas/diagnostics-waiting-times-and-activity/monthly-diagnostics-waiting-times-and-activity/monthly-diagnostics-data-2025-26/). The aggregate ICB activity/waiting-list dataset and national reconciliation table record both modalities, all 42 ICBs, all 36 periods, and SHA-256 links to original files. The original 504 echo rows for 2024–25 match exactly. The NHS England Open Government Licence attribution above applies. Run `python -m src.forward_data --fetch` to acquire missing archives and `python -m src.forward_data --verify` to reaggregate and compare from the listed hashes. No clinical validation or patient-level data.
 
## RadNet capital investment transfer
The RadNet tables record publicly disclosed factual aggregates extracted
from the issuer's quarterly earnings releases filed with the US SEC
(source URLs per row). Counts include wholly owned and joint venture
centres, and aggregate growth includes acquisitions and new centre
openings; not like-for-like demand growth. Q3 2026 totals independently
cross-checked with the [September 2026 10-Q](https://www.sec.gov/Archives/edgar/data/790526/000162828026072345/rdnt-20260930.htm).
The FY2024 payment mix is divided by selected modality procedure shares
to generate dimensionless scenario weights. Coverage of payment and
volume tables need not match; weights are not actual unit economics.
The financial context CSV records the reported imaging-centre segment
management figures from the Q4 releases; adjusted EBITDA and FCF are
non-GAAP, with issuer-specific capex adjustments. FY2024 capex excludes
equipment-sale proceeds, New Jersey Imaging Network capex and one-time
lease buyouts according to the issuer; FY2025 management capex is not
consolidated GAAP capex. These USD figures contextualise the experiment
but do not calibrate actual company cash flows or prove causality.

Australian transfer: aihw_imaging_chart.csv contains approximate rounded million-service values digitised from the AIHW published Figure 5; not an exact claims microdataset. See docs/australia-protocol.md. idx_financial_context.csv contains reported commercial-context metrics in AUD millions; blank fields are not inferred.

Point-in-time RadNet data: radnet_vintage_quarterly.csv records first-vintage headline group financials, reported network footprint and YTD GAAP cash outflows with SEC filing/acceptance dates and links. radnet_vintage_guidance.csv records imaging segment annual management guidance at each release. The Q3 2026 center count is sourced from same-day 10-Q.
