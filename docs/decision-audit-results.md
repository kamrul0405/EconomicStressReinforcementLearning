# Decision audit results

This extension follows the [decision-audit protocol](decision-audit-protocol.md)
committed locally at ea661cc before the new runs. We evaluated 20 frozen actors
and three deterministic controls on 256 new matched paths per scenario: 23,552
distinct 20-quarter simulated trajectories. The four scenarios are nominal,
higher regional price disparity, a 25% budget cut, and a demand-growth/volatility
shift. Neither the old actors nor the policy weight was selected using these
outcomes. The linear programme (LP) uses only current capacity, price and
demand and a nominal one-quarter-growth forecast; the known budget is shared
with the simulator. It is not a clairvoyant or multi-period optimal benchmark.

## Minimum-objective PPO versus minimum-objective LP

Values are PPO minus LP in percentage points; a negative gap change is
favourable. The paired 95% five-training-seed t intervals condition on the
synthetic paths.

| Scenario | Coverage change | Regional gap change | Minimum access change |
|---|---:|---:|---:|
| Nominal | +0.19 [−0.10, +0.48] | +2.30 [+0.60, +3.99] | −1.23 [−2.25, −0.20] |
| Price disparity | −0.67 [−1.54, +0.20] | −5.52 [−11.32, +0.27] | +2.19 [−0.92, +5.29] |
| Capital cut | +0.16 [−0.03, +0.35] | +1.80 [+0.45, +3.16] | −0.97 [−1.74, −0.19] |
| Demand shift | +0.19 [−0.04, +0.42] | +1.51 [+0.24, +2.78] | −0.76 [−1.52, −0.01] |

The LP has stronger minimum access and smaller gap than minimum PPO in three
scenarios, while the mean total coverage differences are small. Under widened
prices, the directions reverse, but the paired intervals for these three
metrics span zero. The low-access-quarter difference in that scenario is
−0.85 pp [−1.58, −0.13], an exploratory conditional result. The simple
priority comparator remains competitive: under widened prices it has lower
coverage (78.68%) but better minimum access (66.83%) than both minimum PPO
(80.15%, 62.44%) and minimum LP (80.82%, 60.26%). These comparisons expose
a price-sensitive trade-off rather than establishing superiority of RL.

## Crossed inference sensitivity

We recomputed previous 2025–26 paired contrasts with a 10,000-draw
nonparametric bootstrap of training seeds and common shock paths, independently
resampling those two axes but retaining all overlapping panels as a fixed
mixture. No new clinical observations enter this analysis. For minimum-objective
PPO minus nominal range PPO in MRI under pressure-ranked initial capacity:

| Metric | Mean | Original conditional t interval | Crossed bootstrap percentile interval | Leave-one-seed-out range |
|---|---:|---:|---:|---:|
| Coverage | +0.38 | [+0.01, +0.75] | [+0.14, +0.60] | [+0.29, +0.48] |
| Gap | −0.59 | [−1.97, +0.78] | [−1.45, +0.26] | [−0.91, −0.28] |
| Minimum access | +0.32 | [−0.25, +0.89] | [−0.05, +0.68] | [+0.17, +0.48] |

All leave-one-seed-out means retain their direction; equity intervals still
include zero. Bootstrap intervals may be narrower than t intervals because
the small empirical distribution of five seeds does not represent their full
sampling uncertainty. Do not treat this sensitivity check as a better-calibrated
confidence interval or proof of a joint benefit. The panels share ICBs, so
resampling them as though they were independent would exaggerate precision.
No adjustment for multiple outcomes or scenarios.

![Decision audit](../figures/decision_audit/decision_audit.png)

## Reproduction

The extension used Python 3.12, SciPy 1.17.0, NumPy 2.3.5 and gymnasium 0.29.1
on CPU. The same SciPy version is added to the requirements; the original
project retains its NumPy 1.26.4 pin. The tests check LP feasibility and
optimality against a 10,001-point independent grid, edge cases and paired
bootstrap invariants. Data provenance and previously released actors remain
unchanged. The full command fits no models:

```sh
python -m src.decision_audit --verify
python -m src.decision_audit --verify --traces
python scripts/decision_audit_figure.py --verify
```

The traces-only command regenerates the three CSV tables; a full replay
adds solver and actor evaluation. Exact spending vectors may vary among LP
optima across solver/platform settings. Raw outcomes, labels and all metrics
are available in [results/decision_audit](../results/decision_audit/). The
cloud-rendered plot uses the project's Liberation Serif fallback; regenerate
with Times New Roman installed to match the manuscript typography.

This is an AI-assisted research extension, not a new independent clinical
dataset, and the previous coursework release remains preserved at 2ba48f2.
