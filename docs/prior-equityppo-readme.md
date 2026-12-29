# ReinforcementLearningEquityPPO

**Equipment prices and equitable outpatient investment with proximal policy optimisation**

**BIOE70077 · Reinforcement Learning for Bioengineers**

How much coverage does a health system give up when it invests in the region with the poorest access? In four simulated outpatient regions, an equity penalty reduced the gap in service rates by **12.57 percentage points** and reduced total coverage by **0.94 points**. The uncertainty interval extended above the one-point limit set before training. A simple rule that prioritised the lowest capacity-to-demand ratio achieved a smaller gap at similar coverage.

[Graphical abstract](figures/journal/overview.pdf) · [Study design](docs/protocol.md) · [Price experiment](docs/price-protocol.md) · [Methods and limitations](docs/methods.md) · [Evidence guide](docs/rubric.md) · [NHS data](data/README.md)

## What the investment bought

![Regional capital shares and changes in the percentage of demand served over 20 quarters](figures/journal/allocation.png)

Each policy invests three units of capital per quarter for five years. **Standard PPO** maximises system coverage. **Equity PPO** subtracts a quarter of the gap between the highest and lowest regional service rates from its reward. Both policies order equipment at the current price and receive the capacity one quarter later.

The two ends of each ribbon show the same region under the two policies. Region C starts with the largest relative shortage and the highest equipment price. Its share rises from 17.3% to 60.2%. It serves an additional 14.2 percentage points (pp) of demand on average. Service falls in the other three regions.

[Quarterly decision model](figures/journal/decision.pdf) · [Region C through time](figures/journal/trajectory.pdf) · [Raw regional results](results/study/quarterly.csv)

## Reproducing one published result

The starting point is Schulman, Wolski, Dhariwal, Radford and Klimov, [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347v2), arXiv:1707.06347v2 (2017), sections 6.1–6.2, Figure 3 and Table 3. We reproduce the early part of the InvertedPendulum PPO (Clip) curve using the [CleanRL implementation](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action.py) at commit fe8d8a0, described by [Huang et al., JMLR 23(274), 1–18 (2022)](https://www.jmlr.org/papers/v23/21-1342.html). The trainer is unchanged and its [MIT licence](vendor/LICENSE) is included.

We initialise new networks for the healthcare application. The outpatient simulator, equity objective, four allocation rules, price experiment and capital recovery analysis were developed for this project.

![Mean and range of local PPO returns compared with four readings from the source paper](figures/journal/replication.png)

Mean return over the final 100 completed episodes was 987.94 across five training seeds. At 32,768 steps the local mean was already 1,000, compared with about 296 on the published curve. The scaled run reproduces near-ceiling performance but differs in early learning. The implementation, simulator version and training horizon differ. Diamonds are approximate readings of the source plot.

## Main experiment on 128 matched paths

The prespecified question was whether equity PPO could narrow the gap by more than 5 pp at a coverage cost below 1 pp. Both paired 95% intervals had to clear their thresholds.

![Gap reduction, coverage cost and minimum regional access gain with paired 95% intervals](figures/journal/effects.png)

The gap fell by 12.57 pp (10.61–14.53) at a coverage cost of 0.94 pp (0.67–1.22). Only the gap criterion was established. Minimum regional access rose by 8.60 pp and maximum access fell by 3.97 pp. The [priority rule](results/study/priority.csv) produced a gap 1.02 pp smaller than equity PPO (0.49–1.56). The [fixed spending comparison](results/study/feedback.csv) found little added coverage from reacting to each new observation.

## Why prices matter

We evaluated the original policies on 256 fresh paths, then compared them with ten additional fits under the [price protocol](docs/price-protocol.md). This second set of paths gives a separate estimate of the original coverage loss. In the second price structure we replaced the four regional price medians with their harmonic mean. This preserves expected purchasing power when capital is divided equally. Quarterly price shocks remain. Reported intervals pair five training seeds and condition on the test paths. Positive changes in coverage and visits favour equity PPO. A positive gap reduction means inequality decreased.

|Price experiment|Change in coverage (pp)|Reduction in regional gap (pp)|Change in five-year appointments|
|---|---:|---:|---:|
|Original medians|−0.96 [−1.25, −0.67]|12.65 [10.70, 14.61]|−84.1 [−109.2, −58.9]|
|Original orders repriced|+0.13 [0.10, 0.16]|10.22 [8.74, 11.70]|+10.6 [7.5, 13.7]|
|Common median and retraining|+0.10 [0.07, 0.14]|7.75 [5.70, 9.80]|+8.6 [5.9, 11.3]|

The coverage cost changed by 1.06 pp [0.79, 1.34]. At regional prices, equity PPO supplied 102.9 fewer slots and left 18.8 fewer idle, a net loss of 84.1 visits. After retraining at the common median, it supplied 2.6 more slots and left 6.0 fewer idle. The exploratory curve below holds orders fixed and plots coverage **cost**, the negative of the coverage change above. The crossover measures convergence of purchasing power. It does not estimate a procurement discount.

![How the price structure changes coverage costs and the net contribution required to recover capital](figures/journal/price.png)

Capital recovery uses the additional appointments above a no-purchase path with depreciating inherited equipment. At a hypothetical annual discount rate of 4%, the required contribution per 100 extra appointments rose from 10.41 to 12.11 capital units under regional medians. At the common median it fell from 10.40 to 10.25. The model has no real-world currency, clinical outcomes or operating cost estimates. See [table and figure provenance](docs/methods.md) and [numeric contrasts](results/prices/contrasts.csv).

## Check the evidence without training

Tested on Windows with Python 3.11.9. Run in the project root. No GPU, external data download or PyTorch installation is needed to replay the evidence. Installation requires package access. Verification runs offline in a temporary folder and leaves the original logs untouched.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-analysis.txt
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python scripts/verify.py
~~~

- **Supplementary ZIP.** The verifier uses logged orders and service trajectories. It regenerates 20 tables, the price path bank and 21 figure files in about 10–20 seconds on the test laptop. The actor test is skipped. The ZIP excludes fitted weights and the paper. The verifier rejects missing evidence and partial actor sets.
- **Full Git clone.** Clone [the repository](https://github.com/kamrul0405/ReinforcementLearningEquityPPO) and check out the revision in the paper. The [study actors](https://github.com/kamrul0405/ReinforcementLearningEquityPPO/tree/main/results/study/raw), [price actors](https://github.com/kamrul0405/ReinforcementLearningEquityPPO/tree/main/results/prices/raw) and [stable-build actor](https://github.com/kamrul0405/ReinforcementLearningEquityPPO/tree/main/results/study/stable) allow a new evaluation of all policies. This took 18–29 seconds on the test laptop, including the original 16 tests. The current suite contains 38 tests, including completeness, table structure, array integrity, stress-path pairing and independent planning controls. All 20 CSVs, 84 arrays or trajectory bundles and 21 figure exports matched in our Windows test. The verifier accepts numerical differences up to absolute 0.00001 plus relative 0.000001. It reports renderer differences separately.
- **Regenerate in place.** Run the same Python executable with scripts/rebuild.py to write the analysis outputs, or scripts/rebuild.py --figures-only for the six manuscript figures and the graphical abstract. The current figures are in figures/journal in PDF, editable SVG and 320 dpi PNG. The figures use Times New Roman installed on Windows. Other systems can use Liberation Serif or STIXGeneral for previews. Earlier study and pilot figures remain in separate directories because they document different experiment stages; only the journal figures are the manuscript artwork.

## Independent frozen-policy stress test (exploratory)

The original study remains unchanged. A separately specified, post hoc
[stress protocol](docs/stress-protocol.md) assesses the 15 frozen PPO actors and
four rules on 512 new matched paths under six synthetic conditions. These include
faster growth, higher volatility, a capital cut, loss of initial Region C
capacity, and all four together. No retraining or test-set tuning was performed.

![Four robustness contrasts](figures/stress/stress.png)

The moderate equity policy still reduces the regional gap versus standard PPO
in all six scenarios, but its coverage and fairness trade-offs change. The
priority rule remains a strong alternative. Under combined stress, moderate
equity PPO improves coverage by 0.18 pp over the priority rule but has a gap
2.15 pp larger. The results are exploratory, conditional on hypothetical
stress settings and five paired training seeds, not real-world forecasts.

[Full interpretation](docs/stress-results.md) | [Policy levels](results/stress/summary.csv) |
[Paired contrasts](results/stress/contrasts.csv) | [Path-level outcomes](results/stress/outcomes.npz)

Full clone: replay the frozen actors; supplementary archive: recompute
all summaries from the recorded path-level outcomes (cannot independently
rerun actors without weights). Both modes are included in scripts/verify.py.

~~~powershell
python -m src.stress --verify
python -m src.stress --verify --traces
python scripts/stress_figure.py --verify
~~~

## Independent planner and training-budget check

The [follow-up protocol](docs/examiner-extension-protocol.md) defines three separate controls:
an independent 500-episode random InvertedPendulum policy, a 65-candidate receding-horizon
model-based planner, and 10 matched longer-budget PPO fits (98,304 instead of 65,536 steps).
The random policy averaged 6.18 return per episode; the trained original policy's mean
over the final 100 training episodes was 987.94. These windows are not identical evaluation
protocols, and the scaled reproduction does not establish superior sample efficiency.

![Independent planning comparator](figures/extension/planning.png)

The model-based planner is given the simulator dynamics and future median parameters,
but no realised future shocks. In the main experiment moderate-equity PPO has a 0.63 pp
larger gap than the planner (95% interval 0.09–1.16), with a coverage difference of
−0.17 pp (−0.38 to 0.04). The strong-penalty PPO has a smaller gap than its corresponding
planner, at a modest coverage cost. These are measured trade-offs, not an optimal frontier.

![Training-budget comparison](figures/extension/budget.png)

Increasing both matched budgets to 98,304 steps narrowed the moderate policy's own gap
by 1.13 pp while changing coverage by only +0.02 pp. Standard PPO gained 0.19 pp coverage
but widened its gap by 2.09 pp. The moderate-versus-standard coverage cost grew from
0.96 to 1.14 pp, so the original joint thresholds remain unsupported. [Detailed interpretation](docs/examiner-extension-results.md).

[Planner comparisons](results/planning/comparison.csv) |
[Random control](results/random_control/summary.csv) |
[Budget sensitivity](results/budget/contrasts.csv)

The full clone can rerun all actor evaluations; the supplementary ZIP excludes fitted
actors but includes all logged training runs and matched outcomes. Run the original
random controller in the training environment and reproduce the analysis offline:

~~~powershell
python -m src.random_control --verify
python -m src.planning --verify
python -m src.longer_fit --workers 2
python -m src.budget_eval --verify
python scripts/extension_figure.py --verify
~~~

To reproduce the longer fits without overwriting the recorded evidence, first make
the fresh rerun tree described below. Copy the original budget actors or fit the
original budget in that tree; then run the longer fits and python -m src.budget_eval.
The 50% larger budget also lengthens the default learning-rate anneal. No checkpoint
or reward weight was chosen from the held-out outcomes.

## Release and typography checks

All 22 figure PDFs embed Times New Roman. The manuscript uses Times New Roman
for prose and NewTX for mathematical symbols. To inspect the embedded fonts,
install the optional PyMuPDF dependency (not needed for the numerical replay):

~~~powershell
.\.venv\Scripts\python -m pip install PyMuPDF==1.27.2.3
.\.venv\Scripts\python scripts/check_fonts.py
# If the manuscript PDF is available locally:
.\.venv\Scripts\python scripts/check_fonts.py --paper paper/study.pdf
~~~

Create a supplementary archive directly from a committed revision, rather than
copying the working directory. This prevents stale local build files and
uncommitted changes from entering the release; fitted actors, font files and
the manuscript are excluded. The archive records the full revision and a
SHA-256 manifest of its contents.

~~~powershell
python scripts/package.py ..\Outpatient-investment_supplementary.zip
~~~

Use a new filename for every release. The packager refuses to overwrite an
existing archive. Extract and run the verifier from that extracted folder
before distribution. The verifier checks packaged file hashes before recomputing results.

## Domain-randomised PPO and regional NHS workload transfer (exploratory)

Training across uncertain starting capacity, demand growth and demand volatility adds ten matched 98,304-step fits (983,040 new training transitions), keeping the original PPO implementation, both reward objectives and five seeds. The 256-path independent evaluation found a moderate-equity PPO reward gain of 0.31 pp (0.02–0.60) averaged across four nonnominal scenarios, dominated by a shift in the relative capacity shortfalls (+2.41 pp, 1.80–3.02). On the nominal scenario reward instead fell 0.91 pp (0.50–1.32 loss). This is a generalisation trade-off, not proof of algorithm superiority.

![Domain randomisation contrasts](figures/randomisation/domain.png)

A separate workload stress uses actual completed echocardiography activity from 42 NHS commissioner-parent ICBs, comprising 1,992,996 procedures over 12 months (504 ICB-month totals). The 42 cyclic ICB panels place every observed regional quarterly profile in each synthetic slot, on 128 fresh matched paths per panel. Under this perturbation randomized moderate PPO gains 0.52 pp coverage but widens the gap by 4.91 pp and loses 0.71 pp in reward relative to nominal training. The priority rule remains competitive. These are observed workload shapes imposed on a synthetic environment, not actual demand or clinical validation.

![Regional workload stress](figures/randomisation/icb.png)

[Protocol](docs/randomisation-protocol.md) | [Regional protocol](docs/icb-protocol.md) | [Results and limitations](docs/randomisation-results.md) | [Data source and licence](data/README.md) | [Full contrasts](results/randomisation/contrasts.csv) | [ICB contrasts](results/icb/contrasts.csv)

The full clone re-evaluates all actors; the offline supplementary archive retains path-level outcomes and training logs and verifies tables using `--traces`. Use the verifier for both extensions.

## Forward multi-year workload and minimum-access reward

Five additional matched fits use the alternative H + 0.25 minimum-access objective, keeping the original environment and 98,304-step training budget (491,520 extra transitions). On the fresh base synthetic bank, relative to range-penalised PPO, coverage rose 0.27 pp but the access gap widened 2.71 pp and minimum access decreased 1.42 pp. Under the changed-capacity case, minimum access instead improved 1.31 pp. A minimum bonus is not automatically a better policy.

We downloaded 24 additional official NHS DM01 files and audited all 36 months from April 2023 to March 2026, including 5.84 million echo and 14.08 million MRI completed procedures across 42 complete ICBs. Actual chronological activity profiles are normalised only to 2023–24 and followed through 2024–25 into a new 2025–26 time holdout. A second synthetic initial stock scenario ranks capacity ratios by historical waitlist pressure. Across both modalities, the minimum objective slightly increased coverage but worsened equity under original stocks; pressure-ranked results point in a more favourable direction but do not establish joint improvement. The priority comparator remains strong. This is empirical workload-informed transfer within a synthetic simulator, not real patient-level validation.

![Forward workload replay](figures/forward/forward.png)

[Pre-specified protocol](docs/forward-protocol.md) | [Results and limitations](docs/forward-results.md) | [Source manifest](data/forward_sources.csv) | [Full contrasts](results/forward/contrasts.csv)

## Training from scratch

Install the training packages in the virtual environment and use a separate fresh copy without any prior fits. Keep the original evidence untouched. The following makes that copy from the repository root in PowerShell. Choose an unused destination. Run the analysis commands shown below inside the new folder. A job with matching metadata is skipped on resume.

~~~powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install -r requirements-replay.txt
& $python -m pip check
New-Item -ItemType Directory ../allocation-rerun -ErrorAction Stop
Copy-Item -Recurse src,vendor,configs,scripts,data,tests ../allocation-rerun
New-Item -ItemType Directory ../allocation-rerun/results/study -Force
Copy-Item results/study/figure3_reference.csv ../allocation-rerun/results/study/
Set-Location ../allocation-rerun
& $python -m src.fit benchmark --workers 2
& $python -m src.fit health --workers 2
& $python -m src.price_fit --workers 2
& $python scripts/rebuild.py
~~~

[Main configuration](configs/study.json) · [Price experiment](configs/prices.json) · [Original and stable installations](docs/environment.md)

Both tasks use five seeds (11–15), 2,048-step rollouts, minibatches of 64, 10 epochs, clip width 0.2, initial learning rate 0.0003, gamma 0.99 and GAE lambda 0.95. The benchmark uses 131,072 steps per seed. Each healthcare policy receives 65,536 steps. Regional weights are 0, 0.25 and 2. Common-median weights are 0 and 0.25. See the JSON next to each training log for every trainer argument. The additional stable-build check is described separately in the methods.

On this Ryzen 7 260 laptop with 15.3 GiB usable RAM, the five benchmark fits took 138–144 seconds each, the 15 regional fits 64–85 seconds and the ten common-median fits 50–57 seconds. Total worker time was 39.2 minutes for these 30 fits. Allow approximately 45–55 minutes sequentially or 22–35 minutes with two workers, excluding installation. The largest recorded worker peak was below 605 MiB. Workers use one numerical thread each. The launcher caps concurrency at three and lowers it when memory is limited. Use one worker if other programs occupy most of the RAM. Stable builds may change fitted policies slightly. Always compare paired conditions from the same build.

## Source checks

The source paper and the coursework manuscript are excluded. To re-read the published reference points, download [version 2](https://arxiv.org/pdf/1707.06347v2) and run the following optional commands with the PDF path substituted. The reader checks the grid, line colour and span. It uses PyMuPDF only for this step. The CSV of five reference points is already included.

~~~powershell
.\.venv\Scripts\python -m pip install PyMuPDF==1.27.2.3
.\.venv\Scripts\python scripts/paper_points.py path/to/1707.06347v2.pdf
~~~

For NHS data see the [separate rebuild instructions](data/README.md). For the [exploratory pilot](docs/study.md) only, use scripts/benchmark.py, python -m src.pilot and scripts/analyse.py with configs/pilot.json. That study measured service one period earlier. Never pool its estimates with those in results/study.

## Research software

Training uses CleanRL, Gymnasium and PyTorch. NumPy replays logged decisions and Matplotlib produces the figures. The reported results come from the recorded experiments. Source-plot readings and NHS activity totals are identified separately.

## Research provenance and acknowledgement

The research contribution concerns the outpatient investment formulation, equity
objective, controlled allocation comparisons and interpretation. The two-layer
actor–critic architecture and PPO training routine are inherited from the cited
CleanRL implementation, not claimed as a new neural architecture.

OpenAI ChatGPT/Codex (GPT-6.3 Astra, as identified by the author; [ChatGPT](https://chatgpt.com/),
[Codex](https://openai.com/codex/)) supported prototyping, implementation,
experiment execution, figures and technical review. The OpenAI ChatGPT assistant
Zero and integrated web search, computer-use and GitHub tools assisted source
checks, local experiments, validation and repository maintenance. Results are
from recorded simulator runs, not generated numerical claims. The author is
responsible for reviewing the results, research decisions and disclosure before
submission.

## Price-aware decision and inference audit (exploratory extension)

A transparent one-step linear programme directly optimises feasible regional
spending under the same spending ratio and budget as the PPO agents. It has
no realised future information. On 23,552 fresh matched simulated trajectories,
minimum-access PPO had a 2.30 pp larger gap and 1.23 pp lower minimum access
than the corresponding LP in the nominal case. Under increased price
disparity the direction reversed, but the conditional seed intervals for
coverage and equity crossed zero. This reinforces the importance of strong
decision-theoretic controls, not a claim that reinforcement learning wins.

![One-step benchmark and uncertainty sensitivity](figures/decision_audit/decision_audit.png)

A separate crossed bootstrap of training seeds and matched shocks keeps the
overlapping historical ICB panels fixed. In pressure-ranked MRI replay the
held-out minimum-objective coverage contrast remains positive under each
leave-one-seed-out comparison, while gap and minimum-access intervals still
cross zero. Five training seeds preclude calibrated population inference.

[Protocol](docs/decision-audit-protocol.md) · [Results and limitations](docs/decision-audit-results.md) ·
[Numeric outcomes](results/decision_audit/contrasts.csv) ·
[Uncertainty sensitivity](results/decision_audit/uncertainty.csv).

```sh
python -m src.decision_audit --verify --traces
python scripts/decision_audit_figure.py --verify
```

The frozen-actor full replay omits `--traces`. No new fits or changes to the
prior coursework release are required. The additional research implementation
and analysis were AI-assisted.

## GPU-accelerated policy search and multi-period planning (exploratory)

A five-coefficient, shared regional policy was trained using the cross-entropy
method on the RTX 5070 through NVIDIA OpenCL. Ten fits screened 52.43 million
candidate-path rollouts (repeated training evaluations, not independent
paths). CPU simulation independently checked the GPU actor outputs.

![GPU training and paired benchmark contrasts](figures/gpu_search/gpu_search.png)

On a new 126,976-trajectory held-out test, minimum-access CEM and minimum-access
PPO had similar measured coverage and uncertain differences in access. CEM
reduced its gap by 15.73 pp relative to coverage-only CEM at a 0.96 pp coverage
cost, reinforcing the importance of objective design rather than PPO alone.
A separate 13,824-trajectory experiment evaluates a four-quarter receding-
horizon LP; its modest coverage gains do not always improve equity.

[GPU protocol](docs/gpu-search-protocol.md) | [Planning protocol](docs/mpc-protocol.md) |
[Results and limitations](docs/gpu-search-results.md) | [GPU training log](results/gpu_search/training.csv) |
[GPU contrasts](results/gpu_search/contrasts.csv) | [MPC contrasts](results/mpc/contrasts.csv).

Offline replay does not need a GPU:

~~~powershell
python -m src.gpu_search --verify
python -m src.mpc --verify --traces
python scripts/gpu_search_figure.py --verify
~~~

For an independent GPU retraining run, install requirements-gpu-search.txt
in the analysis environment and run python -m src.gpu_search on an NVIDIA
OpenCL-capable machine from a fresh checkout with the existing GPU results
moved aside. The training command refuses to overwrite existing outcomes.
The new implementation and reporting were AI-assisted and require author review.

## Extended actual PPO training with GPU rollouts

The earlier CleanRL results remain unchanged. A separate clipped PPO trainer
matches the five-feature CEM policy class, uses OpenCL GPU simulator rollouts
and analytic NumPy gradient/critic updates, and completes 2.048 million
transitions for each of ten fits (20.48 million total). Stochastic GPU/CPU
rollout parity and finite-difference gradient checks passed. A fixed validation
bank tracks learning; the last update is evaluated without test-set selection.

![Long-run learning curves and matched held-out contrasts](figures/gpu_ppo/gpu_ppo.png)

On 83,968 additional policy/scenario/path trajectories, the minimum-access
shared PPO reduces nominal gap by 16.72 pp relative to coverage-only shared
PPO, at 0.99 pp coverage cost (95% crossed interval 0.93 to 1.05); the upper
coverage-cost bound still exceeds the one-point threshold. Under widened
prices it gains 2.33 pp minimum access vs the earlier minimum neural PPO,
with uncertain coverage loss. Simple priority remains a competitive reference.

[Protocol](docs/gpu-ppo-protocol.md) | [Results](docs/gpu-ppo-results.md) |
[Learning data](results/gpu_ppo/training.csv) | [Contrasts](results/gpu_ppo/contrasts.csv).

Offline replay:

~~~powershell
python -m src.gpu_ppo --verify
python scripts/gpu_ppo_figure.py --verify
~~~

Independent retraining: install requirements-gpu-search.txt in the analysis
environment, use a fresh checkout with this experiment's existing outcomes
moved aside, then run python -m src.gpu_ppo. It checkpoints completed fits,
refuses to overwrite a completed experiment, and runs GPU parity checks first.
The additional implementation and reporting were AI-assisted; the author
must review the method and evidence before submission.

## Financial capital allocation: private-sector transfer

RadNet's SEC-filed procedure disclosures (21.9 million four-modality
procedures across 11 quarters) inform a new workload-transfer experiment
and a payment-intensity scenario. Actual financial disclosures are reported
separately; equipment prices and contribution are assumptions. Ten matched
finance-objective PPO models complete 10.24 million RTX 5070 rollout
transitions. The finance PPO improves historical-proxy NPV over earlier
standard PPO by 2.12 synthetic units (95% interval 1.40 to 2.86) and minimum
service fulfilment by 3.35 pp. However the price-aware LP is better on NPV,
and none recovers capital over the six-quarter replay at an assumed
0.12-unit contribution. These are not forecasts of RadNet's financials.

![Private operator activity, reported financial ratios and simulated returns](figures/finance/finance.png)

[Protocol](docs/finance-protocol.md) | [Results](docs/finance-results.md) |
[Financial disclosures](data/radnet_financial_context.csv) |
[Contribution sensitivity](results/finance/sensitivity.csv).

Offline replay: python -m src.finance --verify and
python scripts/finance_figure.py --verify.

## International transfer and commercial diligence

The Australian AIHW chart-based workload scenario tests frozen policies in a third country on 17,664 new matched trajectories. Financial PPO gains 11.08 synthetic NPV units vs standard PPO (95% interval 5.21 to 20.33), but the financial LP gains another 1.85. All forced-spend methods lose capital across every simulated path under joint price inflation and margin compression. [Investment committee interpretation](docs/commercial-diligence.md) triangulates the mechanism with separate SEC and ASX issuer disclosures, without claiming real company-level prediction. [Australian protocol](docs/australia-protocol.md) explains approximate annual chart values and interpolation.

Offline replay: python -m src.australia --verify.

![Australian activity and discounted capital returns](figures/commercial/commercial.png)

[Capital scorecard](figures/commercial/capital_scorecard.csv): conditional downside, NPV/discounted capital, and implied residual value required at the mean NPV. The ratio is not annualised or a company return.

## Financial underwriting: point-in-time disclosure backcheck

Seven sequential retrospective quarterly nowcasts use only prior SEC filing-vintage inputs, with simple seasonal and growth-momentum benchmarks. A reported-center-footprint/productivity and capital-cash-flow bridge achieves 3.75% revenue MAPE, 11.14% adjusted EBITDA MAPE and 14.65% cash PPE spend MAPE, versus 3.00%, 14.74% and 19.85% for momentum. Acquisition cash spending remains difficult to forecast. The test does not estimate stock prices or establish that RL forecasts company performance. The Q4 2026 forecast is locked on 29 December 2026 before results publication. [Protocol](docs/financial-forecast-protocol.md) | [Analyst memo](docs/investment-memo.md) | [Locked forecast](results/financial_forecast/locked_2026Q4.csv).

![Financial forecast and capital deployment backcheck](figures/financial_forecast/forecast.png)

## Learning when to commit irreversible capital

Mechanistic extension: identical current cash economics and stationary regime frequencies, different persistence. 60 policies, 786.432m GPU-simulated active transitions (RTX 5070; CPU tabular updates); exact Bellman and transparent standalone-project benchmarks. Exploring-start Double Q recovers 99.3% of known-context optimum, while PPO initial recovery of decisive wait/invest switches is only 13.8% (exploring starts 51.5%, shaping 14.6%, Double Q exploring 76.9%). At high persistence, 0.169 NPV timing premium even at identical five-unit spend and 0.461 additional abandonment value. Misclassification of duration costs 1.278 units vs true DP when persistent demand is assumed iid. History-aware value learning approaches Bayesian history-only optimum. Same-spend timing modestly improves simulated service fulfilment, while financial abandonment lowers it. These are controlled, hypothetical insights, not measured company returns/alpha. [Results and protocols](docs/timing-results.md).

![Mechanistic investment timing](figures/timing/mechanism.png)

![Capital underwriting and secondary healthcare outcomes](figures/timing/capital_edge.png)
