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



def benchmark_windows(root, data):
    """Cross-check 160 logged windows at exact step boundaries."""
    indexed = {}
    for r in rows(data / "benchmark_windows/by_seed.csv"):
        key = int(r["seed"]), int(r["step"])
        check(key not in indexed, "Duplicate benchmark window")
        indexed[key] = r
    check(len(indexed) == 160, "Incomplete benchmark windows")
    for seed in range(11, 16):
        log = (root / "results/study/raw" / f"pendulum-{seed}.log").read_text(encoding="utf-8")
        seq = [(int(a), float(b)) for a, b in re.findall(r"global_step=(\d+), episodic_return=\[\s*([\d.]+)\]", log)]
        s = 0
        for end, reward in seq:
            s += reward
            check(0 < reward <= 1000 and s == end, "Benchmark log accounting")
        for step in range(4096, 131073, 4096):
            r = indexed[seed, step]
            history = [reward for end, reward in seq if end <= step]
            block = [reward for end, reward in seq if step-4096 < end <= step]
            near(mean(block), float(r["bin_return"]), "Window mean")
            near(mean(history[-100:]), float(r["tail100_return"]), "Trailing 100 mean")
            near(len(block), int(r["bin_episodes"]), "Bin count")
            near(len(history), int(r["completed"]), "Completed count")
    for step in (32768, 131072):
        a = [indexed[s, step] for s in range(11, 16)]
        print(f"Window at {step:,} steps | step bin {mean(float(r['bin_return']) for r in a):.2f}; "
              f"trailing 100 {mean(float(r['tail100_return']) for r in a):.2f}")


def one(source, **criteria):
    found = [r for r in source if all(r[k] == str(v) for k, v in criteria.items())]
    check(len(found) == 1, f"Missing/duplicate row: {criteria}")
    return found[0]


def attribution(data):
    source = data / "signal_attribution"
    decisions = list(rows(source / "switches.csv"))
    check(len(decisions) == 360 and all(r["adaptive_branch"] == r["both_branch"] for r in decisions),
          "Expected identical timely branches versus always purchasing both")
    changed = [r for r in decisions if r["adaptive_branch"] != r["fixed_branch"]]
    check(len(changed) == 10 and len({r["seed"] for r in changed}) == 10
          and all((r["build"],r["rho"],r["label_B"],r["label_S"]) == ("0.09","0","0","0") for r in changed),
          "Branch change no longer concentrated in middle quote, both low labels")
    cases = list(rows(source / "settings.csv"))
    check(len(cases) == 108, "Incomplete cash ledger")
    for r in cases:
        near(sum(float(r[k]) for k in ("capacity_cash","served_cash","emergency_cash","transfer_cash")),
             float(r["gross"]), "Cash ledger")
        near(float(r["gross"])+float(r["fees_saved"]), float(r["net"]), "Net ledger")
    fixed = [r for r in cases if r["comparator"] == "fixed"]
    check(len(fixed) == 36 and sum(float(r["net"])>1e-9 for r in fixed) == 33
          and sum(float(r["net"])>1e-9 and abs(float(r["gross"]))<1e-9 for r in fixed) == 24,
          "Fee-only wins versus fixed package")
    net = mean(float(r["net"]) for r in fixed)
    gross = mean(float(r["gross"]) for r in fixed)
    near(net, .00030035118, "Sequential vs fixed package")
    near(gross/net, .75954, "Share of net attributable to gross", .0002)
    print(f"Attribution | 10 branch differences vs fixed; gross accounts for {100*gross/net:.1f}% of net gain; 24 fee-only wins")


def matched_start(data):
    source = data / "matched_start"
    r = list(rows(source / "gates.csv"))
    check(len(r) == 99, "Incomplete matched-start gates")
    for alg, expected in (("PPO",72),("DP",7)):
        group = [x for x in r if x["algorithm"]==alg]
        for x in group:
            differs = any(x[f"branch_{i}{j}"] != x["blind_branch"] for i,j in itertools.product((0,1),repeat=2))
            check(differs == bool(int(x["start"])), "Nonblind matched start")
        check(sum(int(x["start"]) for x in group) == expected, "Matched-start count")
    c = list(rows(source / "comparisons.csv"))
    timed = list(rows(data / "case_balance/cutoff.csv"))
    for alg, expected in (("PPO", .8472558495066), ("DP",.8406245786296)):
        group = [x for x in timed if (x["seed"]=="DP") == (alg=="DP")]
        a = one(c, algorithm=alg, comparator="adaptive")
        b = one(c, algorithm=alg, comparator="selective_parallel")
        gain = float(b["fees"])-float(a["fees"])
        near(gain/float(b["fees"]),.25,"Saving of screened report bill", 1e-8)
        loss = mean(float(x["adaptive"])-float(x["miss"]) for x in group)
        near(1-gain/loss, expected, "Matched-start cutoff", 1e-8)
        near(1-gain/loss,float(b["on_time_to_tie"]), "Archived cutoff", 1e-8)
        print(f"Matched start ({alg}) | staging saves 25% of fees; break-even {100*(1-gain/loss):.2f}% timely")


def tree_certificate(data):
    source = data / "branch_certificate"
    masks = defaultdict(set)
    for r in rows(source / "exact_trees.csv"):
        masks[r["seed"],r["build"],r["rho"],r["equivalence"]].add(r["purchased"])
    labels = tuple(itertools.product((0,1),repeat=2))
    count = Counter()
    costs = defaultdict(list)
    for r in rows(source / "cells.csv"):
        key = r["seed"],r["build"],r["rho"],r["equivalence"]
        target = r["target"].split("|")
        possible = set()
        for col, a, b in itertools.product((0,1),(0,1),(0,1)):
            mask = tuple(tuple(1 if j==col else (a,b)[label[col]] for j in (0,1)) for label in labels)
            leaves = {}
            valid = True
            for label, use, result in zip(labels,mask,target):
                leaf = tuple(v if visible else None for v,visible in zip(label,use))
                if leaves.setdefault(leaf,result) != result:
                    valid = False
            if valid:
                possible.add("|".join("".join(map(str,use)) for use in mask))
        if len(set(target))==1:
            possible.add("00|00|00|00")
        check(possible==masks[key], "Mismatched enumerated acquisition trees")
        # 'Both' is representable by either first order, so masks can coincide.
        check(len(possible)+1==int(r["exact_structures"]), "Incorrect tree count")
        best = min(sum(map(int,p.replace("|",""))) for p in possible)/4
        near(best,float(r["expected_min_orders"]),"Minimum exact report count")
        count[r["equivalence"],len(set(target))]+=1
        costs[r["equivalence"]].append(best)
    for eq in ("branch","first_action","reachable_flow"):
        check(count[eq,1]==18 and count[eq,2]==72,"Changed tree shape")
        near(mean(costs[eq]),1.2,"Exact-tree minimum")
    d = list(rows(source / "delay_detail.csv"))
    check(len(d)==720,"Incomplete tree timing grid")
    for first, expected, failures in (("B_first",.8472558495066,0),("staff_first",.8263658723613,3)):
        g=[r for r in d if r["first"]==first]
        gain=mean(float(r["on_time"])-float(r["parallel"]) for r in g)
        loss=mean(float(r["on_time"])-float(r["second_late"]) for r in g)
        near(gain,.0001,"Equal on-time tree value")
        near(1-gain/loss,expected,"Tree cutoff")
        check(sum(int(r["late_blind_breaches"])>0 for r in g)==failures,"Late tree service exceptions")
    print("Trees | exhaustive exact-mask check; equal minimum 1.2 orders; staffing-first deadline 82.64%, 3/360 service exceptions")


def timing_paths(data):
    source=data/"risk_timing"
    key=lambda r: tuple(r[k] for k in ("quality","accuracy","timely_low","timely_high","comparator"))
    exact={key(r):r for r in rows(source/"summary.csv")}
    mc={key(r):r for r in rows(source/"mc.csv")}
    check(len(exact)==48 and exact.keys()==mc.keys(),"Incomplete Monte Carlo checks")
    for k,r in exact.items():
        near(sum(float(r[k]) for k in ("win","tie","loss")),1,"Path outcome weights")
        for a,b in (("gain","mean_gain"),("loss","loss"),("less_work","less_work")):
            m=mc[k]
            error=abs(float(m[a+"_mc"])-float(r[b]))
            near(error,float(m[a+"_abs_error"]),"Monte Carlo absolute error")
            check(error<=float(m[a+"_bound99"])+1e-12,"MC discrepancy beyond simultaneous bounds")
            check(int(m["n"])==500000,"Monte Carlo draw count")
    for l,h,expected in (("0.85","0.95",.0001184764341311),("0.9","0.9",.0000345310444461),
                         ("0.95","0.85",-.000049414345241871)):
        r=exact["nominal","0.8",l,h,"matched"]
        near(float(r["mean_gain"]),expected,"Selective lateness")
    r=exact["nominal","0.8","0.9","0.9","matched"]
    near(float(r["loss_if_losing"])/FEE,53.53657188914,"Conditional downside (fees)")
    r=list(rows(source/"response.csv"))
    a=one(r,timely_low="0.95",timely_high="0.85",method="late_only")
    b=one(r,timely_low="0.85",timely_high="0.95",method="rates_reversed")
    near(float(a["vs_matched"]),.00003800546475645,"Infer from missed deadline")
    near(float(b["vs_matched"]),-.0002103130211981,"Wrong inference direction")
    print("Path timing | +118.5 to -49.4 millionths at identical 90% aggregate delivery; 144 MC checks passed")

def vendor_dependence(data):
    source=data/"vendor_dependence"
    endpoint=list(rows(source/"endpoints.csv"))
    check(len(endpoint)==396,"Incomplete correctness endpoints")
    details=list(rows(source/"dependence.csv"))
    for alg, targets in (("PPO",(.8472558495066,.9337151223443)),("DP",(.8406245786296,.9482110629423))):
        group=[r for r in endpoint if (r["seed"]=="DP")==(alg=="DP")]
        v=lambda k: mean(float(r[k+"_npv"]) for r in group)
        for d in (r for r in details if r["algorithm"]==alg):
            q,p=float(d["accuracy"]),float(d["on_time"])
            j={"lower":max(0,q+p-1),"independent":q*p,"upper":min(q,p)}[d["dependence"]]
            near(j,float(d["timely_and_correct"]),"Joint feasible correctness")
            value=j*v("timely_correct")+(q-j)*v("late_correct")+(p-j)*v("timely_wrong")+(1-q-p+j)*v("late_wrong")
            parallel=q*v("parallel_correct")+(1-q)*v("parallel_wrong")
            near(value-parallel,float(d["staged_minus_parallel"]),"Joint timing and correctness value")
        q=.8
        good=q*v("timely_correct")+(1-q)*v("timely_wrong")
        late=q*v("late_correct")+(1-q)*v("late_wrong")
        parallel=q*v("parallel_correct")+(1-q)*v("parallel_wrong")
        savings=good-parallel
        cutoffs=1-savings/(good-late),1-savings/(v("timely_correct")-v("late_correct"))
        for a,b in zip(cutoffs,targets):
            near(a,b,"Dependence cutoff")
        print(f"Vendor ({alg}) | unknown timing/correctness dependence shifts cutoff {100*cutoffs[0]:.2f}% to {100*cutoffs[1]:.2f}%")


def bayes(data):
    source=data/"bayes_audit"
    direction=list(rows(source/"direction.csv"))
    for lo,hi,target in ((3,5,-.00012429751925933),(4,4,.00018742367106826),(5,3,.00029605863310161)):
        r=one(direction,correct_low=lo,correct_high=hi,sample="test",algorithm="PPO",mode="separate",rule="adaptive")
        t,s=(lo+.5)/6,(hi+.5)/6
        near(s/(s+1-t),float(r["high_if_called_high"]),"Predictive value of high report")
        near((s+t)/2,float(r["balanced_accuracy"]),"Balanced accuracy")
        a=one(direction,correct_low=lo,correct_high=hi,sample="test",algorithm="PPO",mode="separate",rule="neither")
        near(float(r["npv"])-float(a["npv"]),target,"Asymmetric error effect")
    checks=list(rows(source/"comparison.csv"))
    check(len(checks)==5760,"Incomplete posterior sensitivity")
    for r in checks:
        a,b={"uniform":(1,1),"cautious":(3,3),"jeffreys":(.5,.5),"nominal":(4,1)}[r["prior"]]
        if r["mode"]=="posterior":
            q=(a+int(r["k"]))/(a+b+int(r["n"]))
            near(q,float(r["posterior_q"]),"Predictive mean")
        near(float(r["npv"]),float(r["gross"])-float(r["fees"]),"Bayes net accounting")
    outcomes=list(rows(source/"outcomes.csv"))
    v=list(rows(source/"verification.csv"))
    for split,target in (("cal",.00020551044618684),("test",-.000044439926261522)):
        g=[r for r in outcomes if r["sample"]==split and r["algorithm"]=="PPO" and r["rule"]=="adaptive"]
        check(len(g)==21,"Expected all 21 additional audit outcomes")
        p=[]
        gain=0
        for r in g:
            x=int(r["extra_correct"])
            weight=math.comb(20,x)*math.exp(
                math.lgamma(9+x)+math.lgamma(3+20-x)-math.lgamma(32)
                -math.lgamma(9)-math.lgamma(3)+math.lgamma(12))
            near(weight,float(r["weight"]),"Predictive count probability")
            near((9+x)/32,float(r["post_update"]),"Updated predictive mean")
            p.append(weight)
            gain+=weight*(float(r["revised_net"])-float(r["unchanged_net"]))
        near(sum(p),1,"Probability mass")
        near(gain,target,"Value of 20 additional checks")
        r=one(v,prior="uniform",k=8,n=10,additional=20,sample=split,algorithm="PPO",rule="adaptive")
        near(gain,float(r["gain"]),"Archived verification value")
    print("Audit | equal 75% posterior balanced accuracy but different action; value of 20 more checks +205.5 / -44.4 millionths in calibration / test")


def order_policy(data):
    source=data/"order_policy"
    g=defaultdict(list)
    for r in rows(source/"detail.csv"):
        near(float(r["gross"])-float(r["fees"]),float(r["net"]),"Mixed-order net accounting")
        if r["timeliness"]=="0.9" and r["p_B"]=="0.5":
            g["DP" if r["seed"]=="DP" else "PPO",r["rule"]].append(r)
    for alg,n,expected in (("PPO",360,.00004374308872415),("DP",36,.00004168511947905)):
        values={}
        for rule in ("neither","fixed","parallel","original","mixed"):
            r=g[alg,rule]
            check(len(r)==n and len({(x["seed"],x["build"],x["deploy"],x["extra"]) for x in r})==n,
                  "Incomplete mixed-order comparison")
            values[rule]=mean(float(x["net"]) for x in r)
        near(values["mixed"]-values["parallel"],expected,"Mixed ordering vs parallel")
        check(not any(int(x["context_losses"])>0 or int(x["label_losses"])>0 for x in g[alg,"mixed"]),"Mixed-order expected service exceptions")
        print(f"Mixed ordering ({alg}) | at 90% timely, +{1e6*(values['mixed']-values['parallel']):.1f} millionths vs matched parallel")


def full_replay(directory):
    # Keep the original evaluators isolated: several expect a relative results directory.
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONOPTIMIZE", None)  # Original evaluators rely on assert.
    for name in ("verify_models", "staff_value", "continuation_shift", "continuation_shift_guard",
                 "staffing_path", "staffing_path_curve", "sequential_reports", "cutoff_risk",
                 "case_balance", "report_order_plot", "benchmark_windows", "signal_attribution", "matched_start", "branch_certificate", "risk_timing", "vendor_dependence", "bayes_audit", "order_policy"):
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
    benchmark_windows(root, directory / "results")
    for stage in (attribution, matched_start, tree_certificate, timing_paths, vendor_dependence, bayes, order_policy):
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
