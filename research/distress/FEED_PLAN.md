# Extension: what is the value of current activity data?
Written before new training or comparisons. Existing historical panel and prior results are known.
This is a new grouped robustness exercise, not fresh external data or preregistration.

* Question for a buyer of a diagnostic network: before paying to integrate systems,
  what does fresher operational information contribute beyond simply tuning the purchasing rule?
* Freeze administrative groups as at June 2023 (before first action), allocating sorted
  group codes round-robin to eight folds. Exclude the whole fold from fitting both
  PPO and each comparator. Never move a provider between groups. Require at least
  two eligible providers per simulated pool and positive pre-decision history
  with >=100 average monthly completions in the first nine months. Retain reported
  zeros after the decision. Record exclusions for missing follow-up and sensitivity.
* Fit separately on MRI and CT through April 2025, score held groups only in the
  next three non-overlapping six-month windows ending October 2026. The code sees
  past observations, not future use or new administrative membership. The newer
  feed ends at t-1; the old feed at t-3. Both reference the same nine-month baseline
  ending at t-4. The third arm substitutes recent waiting-list pressure for throughput.
* Joint PPO: paired seeds 21,42,63,84,105,126; tapered exploration as before,
  3600 updates, separate zero- and one-month delivery models. Fixed price 0.60
  monthly rental, 2.40 commitment, unit spot price, double on overflow. Training
  randomises group spot caps 5/10/15% of baseline. Primary: MRI, 10%, one-month
  lead, fresh vs retrained stale PPO, difference in aggregate procurement cost
  divided by stale cost. CT is a transport check with its own training. Secondary:
  new vs equally timely rules and queues, applying a fresh policy to delayed data,
  cap and lead changes, transfer across modalities, price stress, tail losses.
  Train thresholds without any held group. No seed selection. Group bootstrap
  retains time windows together and resamples matched seeds. Not uncertainty
  over all model choices. Simulated prices, not measured NHS cost or patient benefit.

# Other economic checks
1. Conditional vs fixed deployment in the existing illustrative 25-site case.
   At month six observe opening counts in the initial tranche of twenty. Commit
   the remaining five together, under a hard $110m limit even if all five run
   late. Compare decision value, peak funding, opening timing and robustness to
   common delays, cost of capital and exit horizon. Do not infer sponsor returns.
2. Does separating operating cash from capital intensity improve prediction of
   next-year after-investment margins in US care providers? Prior equity tests
   were weak. Use fiscal-year observations and compare to a no-change forecast
   and an unsplit change model in chronological tests. Show failed transfers.
   Do not label capex cuts maintenance deferral or call this a trading signal.