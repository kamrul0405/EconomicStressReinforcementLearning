"""Offline evidence checks. Run from a checkout or extracted supplement; see REPLAY_CORE.md."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean as mean

SEEDS = tuple(range(21, 211, 21))
ORIGINAL = SEEDS[:5]
SETTINGS = tuple(itertools.product((.045, .09, .135), (.025, .085, .13, .28), (.23, .37, .49)))
FEE = .00025
# Fingerprint of the actual binary files, not a digest of the output tables.
CHECKPOINTS = "58dff74fe38524f2ec3705c12494d50bd7808a737f725f10da967f5902e08292"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def near(value, expected, label, tolerance=1e-10):
    check(math.isclose(value, expected, rel_tol=0, abs_tol=tolerance),
          f"{label}: got {value:.12g}, expected {expected:.12g} (+/- {tolerance:g})")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def benchmark(root):
    """Measure the ends of five archived learning curves, not the best episode."""
    first, last = [], []
    for seed in range(11, 16):
        path = root / "results/study/raw" / f"pendulum-{seed}.log"
        log = path.read_text(encoding="utf-8")
        rewards = list(map(float, re.findall(r"episodic_return=\[\s*([\d.]+)\]", log)))
        check(len(rewards) >= 200, f"Incomplete log: {path.name}")
        first.append(mean(rewards[:100]))
        last.append(mean(rewards[-100:]))
    control = list(rows(root / "results/random_control/episodes.csv"))
    check(Counter(int(r["seed"]) for r in control) == {s: 100 for s in range(11, 16)},
          "Expected 100 random episodes for each of seeds 11 to 15")
    random = mean(float(r["return"]) for r in control)
    near(mean(first), 8.324, "First 100 episodes")
    near(mean(last), 987.936, "Last 100 episodes")
    near(random, 6.182, "Random control")
    print(f"Pendulum | first to last 100: {mean(first):.2f} to {mean(last):.2f}; random: {random:.2f}")


def provenance(data):
    events = defaultdict(list)
    splits = defaultdict(set)
    for r in rows(data / "calibration.csv"):
        events[r["event_id"]].append(float(r["vol_DID"]))
        splits[r["cohort"]].add(r["event_id"])
    check((len(events), sum(map(len, events.values()))) == (89, 210), "Closure sample changed")
    check(len(splits["development"]) == 50 and len(splits["holdout"]) == 39
          and splits["development"].isdisjoint(splits["holdout"]), "Closure split changed")
    effect = mean(map(mean, events.values()))
    near(effect, 8.33778073482614, "Event-weighted discharge contrast")
    print(f"US records | 210 pairs, 89 events; discharge contrast {effect:+.2f} log points (descriptive)")

    files = []
    for seed in ORIGINAL:
        files += [f"closure_ppo_{seed}_0.npz", f"closure_ppo_{seed}_1.npz",
                  f"closure_q_seed_{seed}.npz", f"advance/early_B_{seed}.npz",
                  f"audit_value/late_{seed}.npz"]
        for arm in ("late", "B"):
            files += [f"continuation_shift/{arm}_{seed}.npz", f"robustness25/{arm}_{seed+105}.npz"]
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode())
        digest.update((data / name).read_bytes())
    check(digest.hexdigest() == CHECKPOINTS, "Checkpoint set differs from the reference release")
    config = json.loads((data / "continuation_shift/training.json").read_text(encoding="utf-8"))
    check(tuple(config["seeds"]) == ORIGINAL and config["active_per_fit"] == 7_854_210,
          "Retraining manifest changed")
    print(f"Integrity | {len(files)} checkpoint archives matched; ten cost-shift fits recorded")


def policies(data):
    values = defaultdict(dict)
    for name in ("closure_ppo_results", "closure_mdp_results"):
        for r in rows(data / f"{name}.csv"):
            p = r["policy"]
            key = int(r["seed"]), int(r["context"])
            check(key not in values[p], f"Duplicate {p} row: {key}")
            v = float(r["npv"])
            near(v, float(r["npv_A"]) + float(r["npv_B"]), f"{p} hospital accounting {key}")
            values[p][key] = v
    oracle = values["Exact financial DP"]
    check(oracle.keys() == set(itertools.product([0], range(12))), "Incomplete oracle")
    for method, expected in (("PPO", 8.68), ("Double Q", 7.78)):
        full, masked = values[method + " full"], values[method + " capacity-masked"]
        check(full.keys() == masked.keys() == set(itertools.product(ORIGINAL, range(12))),
              f"{method} needs all five matched seeds in all 12 contexts")
        for seed, context in full:
            check(max(full[seed, context], masked[seed, context]) <= oracle[0, context] + 1e-10,
                  f"{method} exceeded exact planning value in context {context}")
        gain = 100 * (mean(full.values()) / mean(masked.values()) - 1)
        near(gain, expected, method + " capacity gain (%)", .005)
        share = 100 * mean(full.values()) / mean(oracle.values())
        if method == "PPO":
            near(share, 99.65, "PPO share of optimum (%)", .005)
        print(f"{method} | full vs masked: {gain:+.2f}%; full as share of exact value: {share:.2f}%")


def pairs(source, field, arms, seeds=SEEDS, **criteria):
    """Match by seed AND setting. Exclude planning controls and calibration rows."""
    groups = defaultdict(dict)
    for r in rows(source):
        if r["seed"] == "DP" or r.get("sample", "test") != "test":
            continue
        if any(r[k] != v for k, v in criteria.items()):
            continue
        arm = r[field]
        if arm not in arms:
            continue
        key = int(r["seed"]), (float(r["build"]), float(r["deploy"]), float(r["extra"]))
        check(arm not in groups[key], f"{source}: duplicate {arm} at {key}")
        groups[key][arm] = r
    check(groups.keys() == set(itertools.product(seeds, SETTINGS)), f"{source}: incomplete grid {criteria}")
    for key, group in groups.items():
        check(group.keys() == set(arms), f"{source}: missing comparator at {key}")
    return groups


def interactions(data):
    by_floor = {}
    for floor, target in (("none", -.000474914), ("delayed", .000535044), ("blind", .000647734)):
        grid = pairs(data / "staff_value/ablation.csv", "arm",
                     ("both80", "occupancy", "staff80", "neither"), floor=floor)
        by_case = defaultdict(list)
        for (_, case), group in grid.items():
            v = {arm: float(r["npv"]) for arm, r in group.items()}
            by_case[case].append(v["both80"] + v["neither"] - v["occupancy"] - v["staff80"])
        by_floor[floor] = {case: mean(z) for case, z in by_case.items()}
        overall = mean(by_floor[floor].values())
        reduced = mean(v for case, v in by_floor[floor].items() if case[1] != .28)
        near(overall, target, floor + " interaction", 5e-10)
        check(overall * reduced < 0, f"{floor}: expected reversal without highest staffing level")
        print(f"Report interaction ({floor}) | all: {overall:+.6f}; omit highest staffing: {reduced:+.6f}")
    switches = [(by_floor["none"][c] > 1e-9, by_floor["delayed"][c] > 1e-9) for c in SETTINGS]
    check((switches.count((False, True)), switches.count((True, False))) == (8, 4),
          "Unexpected report interaction switches")


def reports(data):
    directory = data / "sequential_reports"
    stable = pairs(directory / "values.csv", "rule", ("neither", "adaptive", "fixed", "both"),
                   fee_B=str(FEE), fee_S=str(FEE), accuracy="0.8")
    for key, group in stable.items():
        for arm, r in group.items():
            fee = FEE * (float(r["occupancy_buys"]) + float(r["staff_buys"]))
            near(float(r["fees"]), fee, f"{arm} fees at {key}")
            near(float(r["npv"]), float(r["gross"]) - fee, f"{arm} net value at {key}")
        for k in ("gross", "service"):
            near(float(group["adaptive"][k]), float(group["both"][k]), f"Stable {k} at {key}")
    fees = {a: mean(float(g[a]["fees"]) for g in stable.values()) for a in ("adaptive", "both", "fixed")}
    saving = 100 * (1 - fees["adaptive"] / fees["both"])
    near(saving, 40, "Saving vs both (%)")
    near(fees["fixed"], .000372222222222, "Fixed-package fee")
    print(f"Stable staffing | {fees['adaptive']/FEE:.2f} reports; {saving:.0f}% lower fees than always buying both")

    # First average over seeds within setting; only then count favourable settings.
    targets = {"permanent": (.000283, .000300, 22, 33, 0),
               "half_retained": (-.000303, .000652, 13, 35, 30),
               "annual_reset": (-.000481, .000746, 9, 35, 30),
               "opposite_after_one": (-.001245, .001191, 8, 34, 24)}
    for regime, (v0, vf, w0, wf, losses) in targets.items():
        grid = pairs(directory / "volatility.csv", "rule", ("neither", "adaptive", "fixed"), path=regime)
        comparisons = []
        for base, expected, wins in (("neither", v0, w0), ("fixed", vf, wf)):
            deltas = defaultdict(list)
            for key, group in grid.items():
                a, b = float(group["adaptive"]["npv"]), float(group[base]["npv"])
                if regime == "permanent":
                    near(a, float(stable[key]["adaptive"]["npv"]), f"Stable replay at {key}")
                    near(b, float(stable[key][base]["npv"]), f"Stable comparator at {key}")
                deltas[key[1]].append(a - b)
            averages = list(map(mean, deltas.values()))
            near(mean(averages), expected, regime + " vs " + base, 5e-7)
            check(sum(x > 1e-9 for x in averages) == wins, f"{regime} wins vs {base}")
            comparisons.append(f"vs {base}: {mean(averages):+.6f} ({wins}/36)")
        check(sum(int(g["adaptive"]["blind_losses"]) > 0 for g in grid.values()) == losses,
              f"{regime}: service exceptions changed")
        print(f"{regime} | " + "; ".join(comparisons))

    timing = {}
    for r in rows(data / "case_balance/cutoff.csv"):
        if r["seed"] == "DP":
            continue
        key = int(r["seed"]), (float(r["build"]), float(r["deploy"]), float(r["extra"]))
        check(key in stable and key not in timing, f"Unexpected cutoff row {key}")
        timing[key] = float(r["miss"])
        for arm, row in stable[key].items():
            near(float(r[arm]), float(row["npv"]), f"Cutoff comparator {arm} at {key}")
    check(timing.keys() == stable.keys(), "Incomplete timing cases")
    late = mean(timing.values())
    on_time = mean(float(g["adaptive"]["npv"]) for g in stable.values())
    for arm, target in (("neither", .567919), ("both", .694512)):
        reference = mean(float(g[arm]["npv"]) for g in stable.values())
        crossing = (reference - late) / (on_time - late)
        near(crossing, target, "On-time threshold vs " + arm, 5e-7)
        print(f"On-time break-even vs {arm} | {100 * crossing:.1f}%")


def retraining(data):
    directory = data / "continuation_shift"
    gains = {}
    for menu, expected, failures in (("nominal", .000510, 0), ("shifted", .002298, 45), ("guard", .000337, 0)):
        filename = "guard_values.csv" if menu == "guard" else "values.csv"
        filters = {} if menu == "guard" else {"menu": menu, "floor": "delayed"}
        grid = pairs(directory / filename, "arm", ("both80", "neither"), ORIGINAL, **filters)
        gains[menu] = mean(float(g["both80"]["npv"]) - float(g["neither"]["npv"]) for g in grid.values())
        losses = sum(int(g["both80"]["context_losses"]) > 0 for g in grid.values())
        near(gains[menu], expected, menu + " gross gain", 5e-7)
        check(losses == failures, menu + " service exceptions changed")
        print(f"{menu} | both vs neither: {gains[menu]:+.6f}; service exceptions: {losses}/180")
    reduction = 100 * (1 - gains["guard"] / gains["shifted"])
    near(reduction, 85.3, "Reduction after guard (%)", .05)
    print(f"Guard | {reduction:.1f}% of the extra value lost on the same cases")


def full_replay(directory):
    # Keep the original evaluators isolated: several expect a relative results directory.
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONOPTIMIZE", None)  # Original evaluators rely on assert.
    for name in ("verify_models", "staff_value", "continuation_shift", "continuation_shift_guard",
                 "staffing_path", "staffing_path_curve", "sequential_reports", "cutoff_risk",
                 "case_balance", "report_order_plot"):
        cmd = [sys.executable, "-B", name + ".py"]
        if name != "verify_models":
            cmd.append("--verify")
        print(f"CPU replay | {' '.join(cmd[2:])}", flush=True)
        result = subprocess.run(cmd, cwd=directory, env=env, capture_output=True, encoding="utf-8", errors="replace")
        if result.returncode:
            print(result.stdout, file=sys.stderr)
            print(result.stderr, file=sys.stderr)
            raise ValueError(f"{name} failed. Check the research environment in REPLAY_CORE.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2],
                        help="repository root or extracted supplement containing research/distress")
    parser.add_argument("--full", action="store_true", help="also execute the release's CPU evaluators")
    args = parser.parse_args()
    started = time.perf_counter()
    root = args.root.resolve()
    directory = root / "research/distress"
    check(directory.is_dir(), "Expected research/distress below --root. Extract the full archive first.")
    benchmark(root)
    for stage in (provenance, policies, interactions, reports, retraining):
        stage(directory / "results")
    if args.full:
        full_replay(directory)
    scope = "tables, fingerprints and CPU evaluators" if args.full else "logs, tables and checkpoint fingerprints"
    print(f"PASS | {scope} ({time.perf_counter() - started:.1f}s). No training or raw-data rebuild.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ArithmeticError, csv.Error) as exc:
        sys.exit(f"FAIL | {exc}")

