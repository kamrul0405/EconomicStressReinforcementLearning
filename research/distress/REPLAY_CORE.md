# Check the main results offline

Extract the **whole** supplement, or use a checkout with the archived results. From the folder containing `research`, run:

```bash
python research/distress/replay_core.py
```

Python 3.11 is sufficient. No installation, downloads, GPU, Torch or OpenCL are needed. From this guide’s directory the equivalent command is `python replay_core.py`. A final `PASS` means the checks below agreed with the release; a missing file, incomplete comparison or changed result returns a non-zero exit. If a file is missing, check that the full archive was extracted before attempting to regenerate any outputs.

## What to look for

The quick check reads episode logs and case-level values rather than transcribing the summary tables. It also compares a combined SHA-256 fingerprint of 45 checkpoint archives against this release. That detects an incomplete or mixed set of saved weights; it does **not** evaluate them.

| Comparison | Inputs | Expected result |
|---|---|---|
| InvertedPendulum benchmark | Root `results/study/raw/pendulum-*.log` and `results/random_control/episodes.csv` | Mean first and last 100 episode returns per seed: 8.32 and 987.94. Random control: 6.18. |
| US hospital sample | `calibration.csv` | 210 pairs, 89 events. Averaging pairs within each event first gives a discharge contrast of +8.34 log points. This is descriptive. |
| Capacity visible vs hidden | `closure_ppo_results.csv`, `closure_mdp_results.csv` | Relative difference in mean simulated net present value across 12 contexts: +8.68% for PPO and +7.78% for Double Q-learning. |
| Two reports together vs separately | `staff_value/ablation.csv` | The interaction changes from −0.000475 without a service floor to +0.000535 against the delayed policy. Removing the highest staffing level reverses both signs. |
| Buy the second report conditionally | `sequential_reports/{values,volatility}.csv` | With stable staffing, the rule saves 40% in fees against **always buying both**. It beats the **best preselected package** in 33 of 36 settings, but **neither report** in just 22. Annual staffing resets reverse the mean advantage over neither. |
| Second report reaches the buyer before commitment | `case_balance/cutoff.csv` | Mean break-even delivery rates are 56.8% vs neither and 69.5% vs both. A late report still incurs its fee. |
| Refit the continuation policies, then widen the service check | `continuation_shift/{values,guard_values}.csv` | Service exceptions fall from 45 to 0 of 180 seed-setting pairs. The gross benefit of both reports over neither falls by 85.3%. This follow-up used the same cases. |
| Evaluation window | Root episode logs, `benchmark_windows/by_seed.csv` | 160 reconstructed windows. At 32,768 steps the latest bin averages 1,000, but the trailing 100 average 212.90; the same logs do not establish superior sample efficiency. |
| Cash-flow attribution | `signal_attribution/{switches,settings}.csv` | The staged buyer changes only ten decisions relative to the fixed-package buyer. Reconciled gross cash contributes 76% of the net advantage; 24 of 33 setting wins come entirely from fee savings. |
| Match starting decisions | `matched_start/{gates,comparisons}.csv` and `case_balance/cutoff.csv` | Screening alone saves half the unconditional-order fee saving. Staging saves another 25% of the screened bill. Matched-start break-even is 84.73% timely delivery (PPO) and 84.06% (DP). |
| Exact information trees | `branch_certificate/{cells,exact_trees,delay_detail}.csv` | Enumerate legal label-purchase masks independently of the evaluator. The minimum mean number of timely reports is 1.2. Staffing-first reduces the required delivery rate to 82.64% but introduces three service exceptions. |
| Pathwise timing risk | `risk_timing/{summary,mc,response}.csv` | At the same assumed 90% aggregate delivery, shifting missed deadlines between capacity classes reverses the comparison against selective parallel. Reconcile all 144 saved Monte Carlo errors with exact means and recorded simultaneous bounds. |
| Dependence of punctuality on correctness | `vendor_dependence/{endpoints,dependence}.csv` | Mix all feasible joint endpoints and independently derive adverse break-even rates of 93.37% (PPO) and 94.82% (DP) at 80% accuracy. |
| Bayesian validation and learning | `bayes_audit/{comparison,direction,outcomes,verification}.csv` | Recompute predictive class probabilities, gross/net accounting and Beta-binomial weights. Twenty further hypothetical checks improve calibration value by 0.000206 but lower test value by 0.000044. |
| Allow sequential order to change with delivery risk | `order_policy/detail.csv` | At assumed 90% delivery and equal label frequencies, mixed order improves net value over parallel by 0.000044 (PPO) and 0.000042 (DP), with no recorded conditional expected-service breach in the tested settings. |

Unless marked “Root”, inputs are relative to [results](results/). Report differences are discounted model units, not percentages or money. The 36 settings each receive equal weight after averaging over ten paired seeds. Retraining uses five pairs. Planning controls and calibration rows are excluded from the primary learned-policy comparisons unless explicitly compared. The timing calculation mixes on-time and late values under a common delivery probability, holding the ordering rule fixed.

## Re-evaluate the saved policies

For a deeper check, install the [research dependencies](requirements.txt) in a separate Python 3.11 environment. From the repository root:

```bash
python -m pip install -r research/distress/requirements.txt
python research/distress/replay_core.py --full
```

Installation may need internet access. The replay itself runs offline and takes longer. It runs `verify_models.py` to recover decisions from stored Q-tables and PPO logits and compare them with exact plan values. That evaluator imports PyOpenCL, but does not start GPU training. The remaining checks run `staff_value`, `continuation_shift`, `continuation_shift_guard`, both staffing-path scripts, `sequential_reports`, `cutoff_risk`, `case_balance`, `report_order_plot`, `benchmark_windows`, `signal_attribution`, `matched_start`, `branch_certificate`, `risk_timing`, `vendor_dependence`, `bayes_audit` and `order_policy` in verification mode. The plot checks verify data and, where present, basic PDF integrity, not rendered pixels. Missing optional vector PDFs in a code-only release do not prevent these checks. The Monte Carlo and Bayesian routines can take several minutes. Individual verification commands can also be run from research/distress, e.g. `python vendor_dependence.py --verify`.

Neither mode retrains a model, rematches raw hospital records or reproduces every historical experiment in the repository. The root Torch environment belongs to the original continuous-control training run. Its CUDA development build may no longer be available. Do not install it for these checks or combine its pins with the research environment. The older `verify_baseline.py` also requires pandas and regenerates tables and figures; the quick check reads the original logs without rewriting them.
