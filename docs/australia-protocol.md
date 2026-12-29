# Australia external workload stress test

The third-country exploratory evaluation uses AIHW (Australian Institute of
Health and Welfare), *Pathology, imaging and other diagnostic services*,
Figure 5 (2026), annual Medicare-subsidised imaging activity in 2014–15 to
2024–25. Source: https://www.aihw.gov.au/reports/diagnostic-services/pathology-imaging-and-other-diagnostic-services
and the published [figure](https://viz.aihw.gov.au/t/Public/views/PathologyimagingandotherdiagnosticservicesFigure5_AH26/Figure.png).
The official chart is visible but raw spreadsheet/CSV retrieval failed.
Its 55 point markers were digitised against labelled axis ticks (0 at pixel
477, 12 million at 121) and rounded to 0.1 million claims; not exact raw
counts. The approximate endpoints corroborate the reported 23.9 and 32.2m
total services, and 2024–25 CT 5.2m, ultrasound 12.9m, MRI 1.6m and radiography
11.5m to chart resolution. Source excludes public patients in public hospitals
and some third-party reimbursements; claims are realised activity, not need.

Before examining results: use 2019–20 as initial activity mix (normalised to
400 visits); log-linearly interpolate annual chart observations to 20
stylised quarter-end indices through 2024–25, not actual quarterly data.
Fourth category aggregates diagnostic radiography and nuclear medicine, not
the RadNet mammography category; same four-position policy class under a
changed service mix. Carry forward the synthetic capacity and capital cost
ratios. Evaluate frozen prior policies, no target-domain retraining, on 256
new matched stochastic paths; normalised equal per-visit contribution as
primary, transferred US payment intensity (renormalised to this mix) as
sensitivity only, and combined +25% capital cost/-25% contribution.
All forced-spend policies share the same budget and installation dynamics.

Report NPV, coverage, minimum fulfilment, break-even contribution, fraction
of negative NPV paths and lower-decile NPV (descriptive, conditional on
assumed economics), and crossed bootstrap contrasts. Neither actual profit
nor an investment recommendation; no terminal value. A four-quarter financial
LP uses nominal forecasts, not realised future paths. Do not use the
held-out outcome to tune actors. The fourth category's changed scope and
approximate annual observations make this an exploratory transfer test, not
a like-for-like clinical or financial validation.
