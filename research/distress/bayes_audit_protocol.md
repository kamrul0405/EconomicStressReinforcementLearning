# Can a buyer trust the reported staffing accuracy?

Design fixed before running this extension. This is a hypothetical measurement study within the
existing simulation, not new hospital evidence, a registered trial or a fresh test set.
The previous 80% sensitivity and specificity are assumptions. The calibration and test grids have
been seen in earlier experiments. Here, purchasing decisions use only calibration economics;
the test grid checks transfer without informing those decisions.

## Rule

A staffing vendor labels deployability below 0.10 or at least 0.10. Suppose its probability q of being
correct is common to both classes, sites and dates. Reference checks are hypothetical independent
Bernoulli correctness outcomes given q, based on exact, independent ground truth, with no feedback
before choosing the report package except those checks. Keep the existing independent, correct
occupancy report, equal class weights, known quote and demand persistence, immediate reporting,
permanent staffing state, service screen against the flexible no-report policy, full first-action
menu and existing PPO continuations. Use all 10 paired PPO seeds, with the mean-reward DP
continuation as a separate check. No new controller training or selection of lucky seeds.

Primary: a uniform Beta(1,1) prior and 8 correct out of 10 checks. Other records reporting
the same 80%: 4/5, 40/50 and 80/100. Include no checks as a reference (compare to an assumed .8;
no empirical hit rate then). Other priors: Jeffreys Beta(0.5,0.5), cautious Beta(3,3), and
nominal-centred Beta(4,1). These are sensitivity assumptions, not beliefs estimated from data.
Use the three prices in sequential_reports for both reports, all nine pairs; equal 0.00025 each
is primary. Report model net present value in the same normalised units, after report fees.

For a single possible staff result its predictive correctness is (a+k)/(a+b+n) for k/n correct
and a Beta(a,b) prior. Optimise the branch and purchase decision at that mean, rather than
plugging in 0.8. Compare neither, both, the best precommitted package and the sequential buyer.
Report purchases, service, expected net value and changes in the purchase plan. Assess both
decision rules at the *same* posterior predictive hit rate and at fixed true q=.60,.80,1.00.
Integrate labels exactly; service floors use all compatible calibration cases, not expectations
over q. Verify the .8 plug-in result against the frozen sequential_reports calculations.

## Additional verification

For each record and prior at the primary price, compute the expected value of 1, 5, 20 or 50
additional independent reference checks before committing (20 primary). Enumerate all beta-binomial
counts, update q and reselect the policy using calibration cases only. Compare expected net value
against the initial Bayesian buyer. This is the maximum total cost of validating a vendor for
one decision under the calibration model if testing is immediate, not a price per check. Report
the corresponding change under held-out economics even if negative. Include effects on orders:
decisions can change without changing total report volume. A positive calibration result is
mathematically expected; it need not survive the economic stress test. Report the full grid and
do not use it to select a prior or adjust the .8 benchmark.

## Added falsification: error direction

Added after seeing the symmetric base-case orders and before any asymmetric experiment.
Keep the central 8/10 example with five known cases from each class. Enumerate *all* possible
confusion tables: 3/5, 4/5 or 5/5 correctly labelled high, with 5/5, 4/5 or 3/5 correctly labelled
low, respectively. Use independent Jeffreys Beta(0.5,0.5) priors per class: the total prior
weight stays at two and the posterior predictive balanced accuracy stays exactly 75%.
Recalculate the probability of each label and the posterior distribution of true class
conditional on that label; neither is generally 50:50. Compare a buyer that uses those
specificities and sensitivities with a buyer assuming a common 75% hit rate (and the nominal
80% rule), assessing all at the same class-specific reliability. Use the same service criterion,
PPO and DP controllers, both economics grids and primary fees. This is a robustness exercise,
not an estimate of actual diagnostic performance.
