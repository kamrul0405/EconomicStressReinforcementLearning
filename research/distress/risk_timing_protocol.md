# When does a late staffing assessment change the investment?

## Fixed design before the new replay

This is a follow-up stress test, not a prospective hospital study. The earlier
report study and its average results are already known. No controller or
acquisition policy will be refitted. The question is whether two suppliers
meeting the same average turnaround target can expose a buyer to different
losses. The label and timing assumptions below are hypothetical.

* Use the 10 stored PPO seeds, 36 test economics and 12 initial states in the
  previous equal-weight design. Staffing is permanent, the two labels each
  cost 0.00025 discounted model units, and the original 80%-calibrated
  branches remain fixed. The two potential labels and all six demand shocks
  are identical across buyers in a paired comparison. No future shock is
  revealed to a decision maker. Evaluate exactly against the original replay.
* Stage occupancy and then, if originally requested, staffing. If the second
  report is late, pay both charges but use the original occupancy-only plan.
  Do not learn from a missed deadline. For the primary comparator, buy both
  simultaneously if any possible two-report result could change the no-report
  branch for this seed, quote and persistence; otherwise decline. Also compare
  blanket simultaneous purchase and no reports. Only the extra delay from
  ordering in sequence is at issue. Parallel and first reports are timely.
* Main case: 80% sensitivity and specificity, 90% of ordered second reports
  timely, independent of true staffing. Compare on-time rates for low/high
  usable capacity of 85/95, 95/85, 80/100 and 100/80 percent. The high class
  means at least 10% of spare capacity is deployable, not high occupancy.
  These pairs retain 90% aggregate timeliness because the two hidden classes
  are equally weighted among second orders. Delivery is conditionally
  independent of report error and workload given the true staffing class.
  Include independent 100%, 80% and 0% timeliness as checks. Delay patterns
  are stresses, not estimates of how a supplier acts.
* Repeat with an uncertain common accuracy integrated for one decision:
  uniform Beta(1,1) prior, hypothetical eight correct verifications in ten,
  symmetric reliability, hence Beta(9,3) and predictive mean 0.75. This is
  not an independent validation set, evidence of field reliability, or an
  optimiser that knows the posterior.
* Enumerate the 729 six-year demand paths, exact label and deadline masses;
  report paired mean, win/tie/loss shares, loss conditional on a loss and
  probability of less discounted workload covered (against a common demand
  path). A paired loss is relative to a comparator, not insolvency. Also
  measure branch switches and the share where both value and service fall.
* Cross-check with 500,000 independent simulated deployments, common random
  numbers across alternatives and stresses, NumPy PCG64 seed 31012027.
  Estimate sampling error using the exact second moment and compare the mean
  error and loss incidence to their exact values. Report sensitivity rather
  than selecting whichever stress best supports a conclusion. This is a test
  of numerical reproduction and decision risk under the model, not an
  inference about uncertainty in hospital behaviour or policy efficacy.

### Graphical supplement fixed before replay

At nominal reliability and independent 90% timeliness, save the first 64
draws in simulation order for (i) all deployments and (ii) only those
deployments where a missed second report changes the selected branch. The
conditional set is a mechanism illustration, not a frequency estimate.
Combine coincident paired return paths with multiplicity; do not jitter or
smooth. Also report pointwise empirical 5th, 50th and 95th percentiles from
the entire relevant simulation set (inverse empirical distribution). Time
zero includes report charges only. Year t includes the start-of-year action
cost and end-of-year flow for that year, both discounted to the start.

### Follow-up after seeing the selective-delay results

This is a separate, exploratory falsification. The original buyers above stay
unchanged. The selective-delay reversal may depend on failing to infer
staffing from the arrival or non-arrival of a report. At 80% accuracy, keep
the same orders, charges, first label, no-report buyer, parallel buyer and
trained controllers. Change only the mapping from the information an order
produces to the existing action menu:

1. Update the late branch only, treating a missed deadline as a binary signal.
2. Update both the timely and late branches, since timely receipt itself
   conveys information. If timely, also use the report label.
3. Stress the same update when the assumed low and high timing rates are
   interchanged but the aggregate on-time percentage remains correct.

Use all five 90%-aggregate timing pairs above. Reweight only the original
calibration cases. The no-report service constraint remains in force for all
calibration contexts compatible with the occupancy observation, even at an
extreme timing rate. Compare exact expected net increments against matched
parallel purchase and no purchase, and verify the original frozen results.
No purchase decision is re-optimised and none of the held-out payoffs are
available when choosing a response. This addresses one failure mode, not
full optimality under strategic delay.
