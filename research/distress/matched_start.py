"""Compare staging with parallel orders after the same ex-ante screen.

Offline audit of frozen policy tables, not a new fit.  Python standard library.
"""
import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "matched_start"
FEE = 0.00025
SEEDS = [str(21 * n) for n in range(1, 11)] + ["DP"]
BUILDS = (0.045, 0.09, 0.135)
LABELS = list(itertools.product((0, 1), repeat=2))
ARMS = ("neither", "fixed", "both", "adaptive")
SCREEN = "selective_parallel"


def check(ok, detail):
    if not ok:
        raise ValueError(f"Frozen-design check failed: {detail}")


def records(name):
    with (ROOT / name).open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def central(row):
    return float(row["fee_B"]) == float(row["fee_S"]) == FEE


def family(seed):
    return "DP" if seed == "DP" else "PPO"


def screen():
    """Only pre-report plan tables are used here, never realised payoffs."""
    cells = defaultdict(dict)
    for r in records("sequential_reports/rules.csv"):
        if not central(r) or r["rule"] not in ARMS:
            continue
        k = r["seed"], float(r["build"]), int(r["rho"])
        i = r["rule"], int(r["label_B"]), int(r["label_S"])
        check(i not in cells[k], ("duplicate plan", k, i))
        cells[k][i] = r
    check(set(cells) == set(itertools.product(SEEDS, BUILDS, range(3))), "pre-report grid")
    gates = []
    for (seed, build, rho), table in sorted(cells.items()):
        check(set(table) == set(itertools.product(ARMS, (0, 1), (0, 1))), "label grid")
        plans = {arm: tuple(int(table[arm, b, s]["branch"]) for b, s in LABELS)
                 for arm in ARMS}
        check(len(set(plans["neither"])) == 1, "blind action uses a hidden label")
        # An ex-ante policy: order both only if some joint label could change
        # the entire operating plan (first action AND continuation identifier).
        start = plans["both"] != plans["neither"]
        parallel = plans["both"] if start else plans["neither"]
        check(parallel == plans["both"] == plans["adaptive"], "unequal operating plans")
        for b in (0, 1):
            masks = set()
            for s in (0, 1):
                r = table["adaptive", b, s]
                check(r["first"] == ("start_B" if start else "neither"), "unmatched start")
                check(int(r["buy_B"]) == int(start), "occupancy order differs")
                masks.add(int(r["buy_S"]))
            check(len(masks) == 1, "staffing order uses unseen staffing label")
            if masks == {0}:
                check(plans["adaptive"][2*b] == plans["adaptive"][2*b+1], "hidden staffing")
        staff_count = sum(int(table["adaptive", b, s]["buy_S"]) for b, s in LABELS)
        check(staff_count == 2*int(start), "conditional second-order frequency")
        gates.append(dict(algorithm=family(seed), seed=seed, build=build, rho_index=rho,
                          blind_branch=plans["neither"][0],
                          **{f"branch_{b}{s}": plan for (b, s), plan in zip(LABELS, parallel)},
                          start=int(start)))
    return gates


def outcomes(gates):
    """Validate each model evaluation and reconstruct the parallel costs."""
    starts = defaultdict(list)
    for g in gates:
        starts[g["seed"], g["build"]].append(g["start"])
    values = defaultdict(dict)
    for r in records("sequential_reports/values.csv"):
        if not (central(r) and r["rule"] in ARMS and r["sample"] == "test"
                and float(r["accuracy"]) == 0.8):
            continue
        k = r["seed"], float(r["build"]), float(r["deploy"]), float(r["extra"])
        check(r["rule"] not in values[k], ("duplicate evaluation", k))
        values[k][r["rule"]] = r
    expected = set(itertools.product(SEEDS, BUILDS, (.025, .085, .13, .28), (.23, .37, .49)))
    check(set(values) == expected, "evaluation grid")
    rows = []
    for r in records("case_balance/cutoff.csv"):
        k = r["seed"], float(r["build"]), float(r["deploy"]), float(r["extra"])
        check(k in expected, ("missing or duplicate deadline cell", k))
        expected.remove(k)
        v = values[k]
        check(set(v) == set(ARMS), ("evaluation arms", k))
        x = {a: float(r[a]) for a in (*ARMS, "miss")}
        for a in ARMS:
            check(abs(x[a] - float(v[a]["npv"])) < 1e-11, ("NPV reconciliation", k, a))
            check(abs(x[a] + float(v[a]["fees"]) - float(v[a]["gross"])) < 1e-11,
                  ("fee reconciliation", k, a))
            x[a+"_fee"] = float(v[a]["fees"])
            x[a+"_service"] = float(v[a]["service"])
        for field in ("gross", "service"):
            check(abs(float(v["adaptive"][field])-float(v["both"][field])) < 1e-11,
                  ("parallel outcome mismatch", k, field))
        check(abs(float(r["on_time_service"])-x["both_service"]) < 1e-11, "deadline service")
        # Persistence is equally weighted; B has equal probability of low/high
        # occupancy. Exactly one of these two outcomes triggers a second order.
        start = fmean(starts[k[:2]])
        x["requests"] = start / 2
        check(abs(float(v["adaptive"]["staff_buys"])-x["requests"]) < 1e-11, "requests")
        check(abs(x["adaptive_fee"]-1.5*FEE*start) < 1e-11, "staged fee")
        check(abs(x["both_fee"]-2*FEE) < 1e-11, "parallel fee")
        x[SCREEN+"_fee"] = 2*FEE*start
        x[SCREEN] = float(v["both"]["gross"]) - x[SCREEN+"_fee"]
        x[SCREEN+"_service"] = x["both_service"]
        x["miss_service"] = float(r["late_service"])
        x["build"] = k[1]
        x["algorithm"] = family(k[0])
        rows.append(x)
    check(not expected, "incomplete deadline grid")
    return rows


def avg(rows, field):
    return fmean(x[field] for x in rows)


def compare(alg, rows):
    """A common, independent on-time probability for conditional second orders."""
    good, bad = avg(rows, "adaptive"), avg(rows, "miss")
    for name in ("neither", "fixed", "both", SCREEN, "adaptive"):
        net, fee = avg(rows, name), avg(rows, name+"_fee")
        tie = (net-bad)/(good-bad)
        yield dict(algorithm=alg, comparator=name, reports=fee/FEE, fees=fee,
                   gross=net+fee, service=avg(rows, name+"_service"),
                   net_minus_neither=net-avg(rows, "neither"),
                   staged_minus_comparator=good-net,
                   saving_fraction=1-avg(rows, "adaptive_fee")/fee if fee else "",
                   on_time_to_tie=tie if name != "adaptive" and 0 <= tie <= 1 else "",
                   staged_minus_comparator_at_80=.8*good+.2*bad-net)


def stress(alg, rows):
    """Keep the number of late requests constant, change where they fall."""
    for target, affected in itertools.product((.8, .9), (None, *BUILDS)):
        exposed = [x for x in rows if affected is None or x["build"] == affected]
        share = sum(x["requests"] for x in exposed)/sum(x["requests"] for x in rows)
        rate = (1-target)/share
        if rate > 1:
            # DP has only one seventh of requests at the high quote. A 20%
            # miss rate cannot be concentrated entirely within this group.
            check((alg, target, affected) == ("DP", .8, .135), "infeasible delay pattern")
            continue
        late = [rate if affected is None or x["build"] == affected else 0. for x in rows]
        delivered = sum((1-p)*x["requests"] for x, p in zip(rows, late))
        check(abs(delivered/sum(x["requests"] for x in rows)-target) < 1e-11, "delivery rate")
        def mixed(suffix):
            return fmean((1-p)*x["adaptive"+suffix]+p*x["miss"+suffix]
                         for x, p in zip(rows, late))
        net = mixed("")
        yield dict(algorithm=alg, on_time=target, late_quotes=affected or "all",
                   request_share=share, late_fraction_within_group=rate,
                   staged_minus_neither=net-avg(rows, "neither"),
                   staged_minus_parallel=net-avg(rows, SCREEN),
                   staged_service=mixed("_service"), parallel_service=avg(rows, SCREEN+"_service"))


def table(rows):
    return [{key: f"{value:.12f}".rstrip("0").rstrip(".") if isinstance(value, float)
             else str(value) for key, value in row.items()} for row in rows]


def reconcile(rows, comparisons, scenarios):
    """Audit reported units, including the counterfactual with no delays."""
    controls = {r["comparator"]: r for r in comparisons}
    parallel = controls[SCREEN]
    check(abs(parallel["saving_fraction"]-.25) < 1e-10, "fee split")
    check(abs(parallel["gross"]-controls["both"]["gross"]) < 1e-11, "gross NPV")
    for s in scenarios:
        check(abs(s["parallel_service"]-avg(rows, "adaptive_service")) < 1e-11,
              "reported parallel service")
        check(abs(s["staged_minus_neither"]-s["staged_minus_parallel"]
                  -parallel["net_minus_neither"]) < 1e-11, "reported comparator")
        if s["late_quotes"] == "all":
            p = s["on_time"]
            service = p*avg(rows, "both_service")+(1-p)*avg(rows, "miss_service")
            check(abs(s["staged_service"]-service) < 1e-11, "reported staged service")
            if p == .8:
                check(abs(s["staged_minus_parallel"]-parallel["staged_minus_comparator_at_80"])
                      < 1e-11, "80 percent example")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check saved CSVs without writing")
    verify = parser.parse_args().verify
    gates = screen()
    data = outcomes(gates)
    files = {"gates": gates, "comparisons": [], "delivery": []}
    for alg in ("PPO", "DP"):
        rows = [r for r in data if r["algorithm"] == alg]
        comparisons = list(compare(alg, rows))
        scenarios = list(stress(alg, rows))
        reconcile(rows, comparisons, scenarios)
        files["comparisons"].extend(comparisons)
        files["delivery"].extend(scenarios)
    if not verify:
        OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        result = table(rows)
        path = OUT / (name+".csv")
        if verify:
            check(list(records(path)) == result, f"saved output mismatch: {name}")
        else:
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=result[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(result)
    print("Verified" if verify else "Wrote", len(gates), "pre-report decisions and",
          len(data), "paired evaluations (PPO and DP kept separate).")


if __name__ == "__main__":
    main()
