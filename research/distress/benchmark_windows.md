# How much of the apparent learning speed comes from the averaging window?

This check recalculates Figure 3 from five completed CPU runs. It does not retrain the
agent, choose a new checkpoint or evaluate a frozen policy. The observations are
undiscounted episode returns **during training**. In InvertedPendulum the return is
also the episode length: each surviving step earns one point, up to 1,000.

## Two views of the same training data

At every multiple of 4,096 environment steps, we compute two means for each seed:

- **Step bin:** episodes finishing after the previous boundary and up to and
  including this one. An episode that straddles the boundary contributes its
  whole return in its finishing bin.
- **Trailing 100:** the last 100 completed episodes up to the same boundary.
  This window can span many earlier updates. No incomplete episode or future
  return enters either estimate.

The lines average the five seed means equally. Shading spans the lowest to
highest seed mean, not a confidence interval. Adjacent trailing windows overlap.
The paired points show the last bin (open square) and the last 100 episodes
(filled circle; labelled) for each seed at 131,072 steps.

| Environment steps | Episodes per bin, range | Bin mean | Last 100 mean | Published curve, approx. |
|---:|---:|---:|---:|---:|
| 32,768 | 4–4 | 1,000.00 | 212.90 | 296 |
| 65,536 | 4–5 | 948.08 | 516.36 | 880 |
| 98,304 | 4–5 | 976.04 | 810.80 | 903 |
| 131,072 | 4–5 | 995.12 | 987.94 | 982 |

At 32,768 steps the four episodes in each seed's latest bin all reach the
1,000-step limit. The last 100 episodes span 17,080–22,976 completed steps
per seed, including earlier failures. Their mean is 212.90 (seed range
170.80–229.76). Merely changing the window moves the local estimate from
above to below the published curve at each of the first three landmarks.
At the final landmark the two local estimates are close. The last 100
average 987.94 across seeds (968.73–1,000). The result supports learning
near the ceiling, not an advantage in sample efficiency.

## What was reproduced

[Schulman et al., PPO (Clip), Fig. 3 and Table 3](https://arxiv.org/pdf/1707.06347v2)
report MuJoCo training for one million steps. Their InvertedPendulum-v1
curve is a graphical reference, not their underlying episode log. Section 6.1
uses the last 100 episodes to score its comparison of objectives. The exact
smoothing of Figure 3 in Section 6.2 is not specified. Neither local summary
is assumed to match it.

We used the [CleanRL continuous PPO trainer](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action.py)
on InvertedPendulum-v4 with seeds 11–15. Each run completed 64 rollouts of
2,048 steps (131,072 total), with 10 optimisation epochs per rollout and
minibatches of 64. The initial Adam rate was 0.0003; CleanRL anneals it
over the shorter training horizon. Discount 0.99, GAE parameter 0.95,
clipping 0.2, separate two-layer 64-unit tanh actor and critic, and no
entropy bonus follow the reference settings. The training wrapper records
episode returns before reward normalisation. The environment version, training
budget and implementation differ from the original paper. These are not the
hospital policy's training settings.

## Reproduce and check

From `research/distress` in the research environment:

```text
python benchmark_windows.py
python benchmark_windows.py --verify
```

The first command writes the following under `results/benchmark_windows/`:

- `by_seed.csv`: 160 seed–step rows, including completed episodes, both means,
  number of episodes in the bin, completed steps spanned by the last 100 and
  length of the unfinished episode.
- `windows.csv`: 32 sets of equal-seed averages and ranges.
- `landmarks.csv`: four comparisons matched to the reference curve.
- `replication.pdf`: vector Figure 3. This replaces the earlier plot from
  `journal_front.py`, which is written to a different directory.

Verification works offline without the rendered PDF. It checks the local trainer
against the pinned upstream source (SHA-256 after LF normalisation), all five
argument records, episode timing and coverage, the original replication summaries
and all three new CSVs. If the rendered PDF is present it also checks PDF structure,
page dimensions and embedded font type. Inputs are the root `configs/study.json`,
`vendor/ppo_continuous_action.py` and `results/study/` (the raw
`pendulum-*.log` and `.json` files, `replication.csv`, `landmarks.csv` and
`figure3_reference.csv`).

Optional independent check of the published points: supply a local copy of the
[arXiv v2 PDF](https://arxiv.org/pdf/1707.06347v2) and PyMuPDF (tested with
1.27.2.3). Run `python benchmark_windows.py --verify --source-pdf PATH_TO_PDF`.
The script checks the original file digest and locates the purple PPO line in
the upper-right panel of page 7. It maps vector coordinates to the printed
axes and linearly interpolates at each stored step, including one million as
a source-only check. Rounded values agree with the archived landmarks. These
estimates describe the line drawn in the paper, not exact published run values.
