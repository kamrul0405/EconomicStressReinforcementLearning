# Before the first decision: a report on one hospital or a later report on both?

Read READ_FIRST.md for the current figures and distributional results. This log records the experiments behind Figures 1, 2 and 9. For the MRI and CT replay (Figure 13), see NETWORK_GUIDE.md. The two experiments use different data, actions, horizons and outcomes. The English replay is a related test of timing, not a replication of the numerical threshold. Earlier figure numbers in research logs refer to previous drafts.

## Reproduce without training or internet

Work from research/distress with Python, NumPy, pandas and Matplotlib. Use the packaged calibration and policy files. Run in order:

    python audit_information.py --verify
    python audit_precision.py --verify
    python audit_ppo.py --verify
    python audit_access.py --verify
    python audit_figures.py

These programs check the stored tables in results/audit_value and draw the earlier evidence23.pdf, mechanism23.pdf and timing23.pdf. The graphics also use matched_summary.csv, sensitivity.csv and forecast_comparison.csv in results. The archived bar chart rounds independently; the current Figure 2 plots continuous workload. In the example, B minus A equals (0.34 - 0.20 - penalty) times 0.083237806. This calculation conditions on the next workload and omits discounting and equal purchase charges. It is not a six-year break-even condition.

## What the comparison identifies

Demand and initial investments convey no information on the four equally likely occupancy profiles. The first choice precedes the first service period. In the late arm a decision still has to be made now, without capacity information; the action is NOT forced to be wait. The full profile is observed from the second decision. In A or B only a single binary observation is available throughout. Site B initially takes 40% of displaced volume; it is not a smaller hospital. Sites have identical baseline volumes.

* timing.csv: use feedback=none for A or B alone, and feedback=reveal, column history, for both from the second decision. Never take the B column from reveal for the single-site policy: it includes both signals. Base case: deploy=.10, extra=.34, build=.08. Average returns across persistence first. Fraction recovered = (policy - blind)/(full - blind). This ratio is undefined for a zero gap. Grid comparisons use differences, not ratios (tie tolerance 1e-9).
* The 15 nonempty subsets are the supports of the posterior. For each candidate action and next load retain only profiles predicting the same observation as the true profile. Since the observation is deterministic and demand exogenous, the remaining profiles are equally likely. Average current contribution and next optimal value across these profiles and loads, discount once, subtract the upfront cost, then maximise over valid actions. No history is observed unless specified. Flag = any emergency use; site = two emergency flags; served = exact total throughput; cash = exact combined operating contribution. The last two are idealisations without measurement noise. Forward propagation from every initial profile checks the backward optimum; full-information controls match all 324 US grid entries. See forward.csv.
* quality.csv and boundaries.csv: noisy binary report with equal sensitivity and specificity p, known by the planner. Each compatible profile has posterior p/2 and each incompatible one (1-p)/2. Re-optimise at each accuracy. The independent calculation matches both deterministic endpoints. Minus one is a sentinel for no strict crossing. The 91.93% threshold is an indifference point, not measured data quality or a target for referral accuracy.
* policy.csv and training.csv: the original categorical PPO with tied actor and critic rows, identical valid actions and 274 updates. Raw profiles determine the simulation but are not supplied separately to either estimator. The greedy policy is checked against saved logits and evaluated exactly over stochastic demand. Pair by seed after averaging over all twelve contexts. Fifteen fits, five paired seeds. Transitions do not represent independent patients or observational evidence.
* access.csv: repeat the optimisation for each weight w from 0 to 1 in steps of .02 using contribution + w times units served. Report the original financial value by subtracting w times discounted service. The access calculation here uses the sum of discounted service divided by the sum of discounted load, not an unweighted mean of context percentages. A bonus on service and a penalty on unmet load give identical rankings for exogenous demand. The weights do not measure clinical harm.

## Check a decision before paying for data

At US scales the financial difference B minus late is 0.001197 in normalised units. That is also the most the planner could pay upfront for the B-only option relative to free delayed reporting in this model. It is not a dollar valuation. A different procurement question is the value of advancing B when a full report is already guaranteed later. Compare B and history within the reveal rows: 0.063826 vs 0.061811, a difference of 0.002015. Full early information gives 0.064364. The incremental value of early B therefore depends on what will be disclosed later.

## Optional retraining

Keep the packaged files for verification. In a disposable copy move the 15 A_*, B_* and late_* NPZ files in results/audit_value to a separate folder before running python audit_ppo.py --train. The script refuses to overwrite trained weights. Use the original GPU trainer's OpenCL environment, then run audit_access.py --verify. Numerical variation may affect greedy choices; retain and compare the old and new results separately. No GPU is needed for saved-policy replay.
