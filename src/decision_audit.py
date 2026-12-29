"""One-step price-aware linear programming and crossed uncertainty sensitivity."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import linprog

from . import forward_eval
from .stress import BASE, METRICS, SEEDS, interval, shock_bank, simulate, write_csv

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "configs/decision_audit.json").read_text())
OUT = ROOT / "results/decision_audit"
PATHS = np.arange(SPEC["path_start"], SPEC["path_start"] + SPEC["path_count"])
METHODS = forward_eval.METHODS + ["priority", "lp_coverage", "lp_minimum"]
CASES = [case["name"] for case in SPEC["scenarios"]]


def allocation(capacity, forecast, price, budget, weight, depreciation):
    """Solve the one-step monotone objective under the same spending constraints.

    Variables are n regional spends, n served quantities, minimum access m,
    and a common lower bound b for spending. x_i in [b, exp(4)*b] makes the
    softmax of bounded actions feasible. Maximise served/total demand + w*m.
    """
    cap, d, p = map(lambda z: np.asarray(z, dtype=float), (capacity, forecast, price))
    n = len(d)
    if n < 2 or cap.shape != d.shape or p.shape != d.shape:
        raise ValueError("Aligned regional vectors required")
    if not np.isfinite(np.r_[cap, d, p, budget, weight, depreciation]).all() or (
        (cap < 0).any() or (d <= 0).any() or (p <= 0).any() or
        budget <= 0 or weight < 0 or not 0 <= depreciation < 1
    ):
        raise ValueError("Invalid allocation inputs")
    R = np.exp(4.0)
    # x = [spend,served,min_access,lower_bound]
    A = np.zeros((4*n, 2*n+2))
    b = np.zeros(4*n)
    for i in range(n):
        A[i, i] = -1/p[i]
        A[i, n+i] = 1
        b[i] = cap[i]*(1-depreciation)
        A[n+i, n+i] = -1
        A[n+i, -2] = d[i]
        A[2*n+i, i] = -1
        A[2*n+i, -1] = 1
        A[3*n+i, i] = 1
        A[3*n+i, -1] = -R
    eq = np.r_[np.ones(n), np.zeros(n+2)][None]
    objective = np.r_[np.zeros(n), -np.ones(n)/d.sum(), -weight, 0.]
    sol = linprog(objective, A_ub=A, b_ub=b, A_eq=eq, b_eq=[budget],
                  bounds=[(0,None)]*n + [(0,di) for di in d] + [(0,1),(0,None)],
                  method="highs")
    if not sol.success:
        raise RuntimeError(sol.message)
    spend = sol.x[:n]
    if spend.min() <= 0 or spend.max()/spend.min() > R*(1+1e-7):
        raise RuntimeError("LP returned infeasible spend ratios")
    # Conversion is exact apart from clipping solver tolerances.
    action = np.clip(1 + .5*np.log(spend/spend.max()), -1, 1)
    return action


def actor(cfg, weight):
    def act(obs):
        cap, demand, price = np.split(np.asarray(obs)[:, :-1], 3, axis=1)
        forecast = demand * (1 + BASE["growth"])  # no scenario oracle
        return np.stack([allocation(c, d, p, cfg["budget"], weight, cfg["depreciation"])
                         for c, d, p in zip(cap, forecast, price)])
    return act


def sample_shock_seed_means(contrast, draws, rng):
    """Independent axis bootstrap for matched effects, fixed panel mixture.

    contrast: training seed x common shock path x metrics. The same indices
    apply to both policies before subtraction; panels were averaged first.
    """
    x = np.asarray(contrast, dtype=float)
    if x.ndim != 3 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite seed x shock x metric contrast")
    ns, npth, _ = x.shape
    seeds = rng.integers(ns, size=(draws,ns))
    paths = rng.integers(npth, size=(draws,npth))
    # Chunk to limit peak memory for large registered draw counts.
    return np.concatenate([x[seeds[i:i+200,:,None], paths[i:i+200,None,:]].mean((1,2))
                           for i in range(0, draws, 200)])


def uncertainty_rows():
    c, r, _, _ = forward_eval.load()
    # modality x regime x panel x method x seed x path x window x metric.
    # Average fixed overlapping panels before resampling shared shock paths.
    c = c.mean(2)[...,1,:]
    r = r.mean(2)[...,1,:]
    rng = np.random.default_rng(SPEC["bootstrap_seed"])
    for mi, mod in enumerate(forward_eval.SPEC["tests"]):
        for ri, reg in enumerate(forward_eval.REGIMES):
            for method in (0,2,3,4):
                ref = c[mi,ri,1]
                target = r[mi,ri][None] if method == 4 else c[mi,ri,method]
                d = target - ref
                seeds = d.mean(1)
                boot = sample_shock_seed_means(d,SPEC["bootstrap_draws"],rng)
                loo = (seeds.sum(0)-seeds)/(len(seeds)-1)
                lo, hi = np.quantile(boot,[.025,.975],axis=0)
                for i,key in enumerate(forward_eval.ALL_METRICS):
                    mean, tlo, thi = interval(seeds[:,i])
                    yield [mod, reg, (forward_eval.METHODS+["priority"])[method], key,
                           mean,tlo,thi,lo[i],hi[i],loo[:,i].min(),loo[:,i].max()]


def run():
    models = forward_eval.actors()
    out = np.empty((len(CASES),len(METHODS),len(SEEDS),len(PATHS),len(METRICS)))
    for i, case in enumerate(SPEC["scenarios"]):
        cfg = dict(BASE, **case["overrides"])
        shocks = shock_bank(PATHS,cfg)
        for k, group in enumerate(models):
            for j, a in enumerate(group):
                out[i,k,j] = simulate(cfg,shocks,a)
        for k,a in enumerate((forward_eval.priority,actor(cfg,0.),
                             actor(cfg,SPEC["minimum_weight"])), start=4):
            out[i,k] = simulate(cfg,shocks,a)[None]
        print(case["name"], "all policies evaluated", flush=True)
    return out


def tables(v, dest):
    expected = (len(CASES),len(METHODS),len(SEEDS),len(PATHS),len(METRICS))
    if v.shape != expected or not np.isfinite(v).all():
        raise ValueError("Invalid evidence cube")
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]; deltas=[]
    for i,case in enumerate(CASES):
        for j,method in enumerate(METHODS):
            for k,metric in enumerate(METRICS):
                x = v[i,j,:,:,k].mean(axis=1)
                if j>=4: ci = [x[0],"",""]
                else: ci = interval(x)
                rows.append([case,method,metric,*ci])
        for method,ref in [(0,5),(3,6),(3,4),(1,4),(2,4)]:
            for k,metric in enumerate(METRICS):
                d = (v[i,method,:,:,k] - v[i,ref,:,:,k]).mean(axis=1)
                deltas.append([case,METHODS[method],METHODS[ref],metric,*interval(d)])
    write_csv(dest/"summary.csv",["scenario","method","metric","mean","seed_lo","seed_hi"],rows)
    write_csv(dest/"contrasts.csv",["scenario","method","reference","metric","mean","seed_lo","seed_hi"],deltas)
    write_csv(dest/"uncertainty.csv",["modality","stock","method_vs_range","metric","mean",
              "conditional_t_lo","conditional_t_hi","crossed_boot_lo","crossed_boot_hi",
              "leave_one_seed_out_min","leave_one_seed_out_max"],list(uncertainty_rows()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces",action="store_true",help="Recompute tables from saved outcomes")
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if args.traces:
        with np.load(OUT/"outcomes.npz",allow_pickle=False) as z:
            for key,val in labels().items(): np.testing.assert_array_equal(z[key],val)
            v = z["outcomes"]
    else:
        v = run()
    if args.verify:
        from scripts.verify import check_table
        with tempfile.TemporaryDirectory() as d:
            tables(v,Path(d))
            for name in ("summary.csv","contrasts.csv","uncertainty.csv"):
                check_table(Path(d)/name,OUT/name)
        with np.load(OUT/"outcomes.npz",allow_pickle=False) as z:
            np.testing.assert_allclose(v,z["outcomes"],rtol=2e-6,atol=2e-5)
        print("Decision-audit evidence verified")
    else:
        tables(v,OUT)
        if not args.traces: np.savez_compressed(OUT/"outcomes.npz", outcomes=v, **labels())


def labels():
    return dict(scenarios=np.array(CASES),methods=np.array(METHODS),seeds=np.array(SEEDS),
                paths=PATHS,metrics=np.array(METRICS))


if __name__ == "__main__":
    main()
