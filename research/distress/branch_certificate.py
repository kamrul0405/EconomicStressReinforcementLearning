"""Exact acquisition trees for the frozen two-report operating plan.

An exploratory certificate, not a new RL model or fresh test sample.
Enumerate all legal deterministic zero/one/two-question trees and verify
their replayed leaves; complete policy and first-action equivalence are
tested separately. The timing stress uses the existing one-report fallbacks.
"""
import argparse
import itertools

import numpy as np
import pandas as pd

from access_floor import C, K, N, R, T
from audit_information import rhos
from sequential_reports import D, LABELS, OLD, NEW, QUOTES, TEST, branches
from sequential_reports import entries, menu, models, score, values

OUT = D / "branch_certificate"
TOL = 1e-10
FEE = .00025
LABELS = np.asarray(LABELS)
FIRST = ["none", "B", "staff"]
ECO_GRID = list(itertools.product([.0, .25, .5, .625, 1., 1.5, 2., 2.5, 4.],
                                 [.2, .5, .8], [0., .25, .5, .75, 1.]))
# Both reports, if requested, arrive at age zero in the main certificate.
# Costs are nonnegative; priors for timing/price sensitivity are hypothetical.


def exact_trees(target):
    """List every exact tree (positive-priced redundant queries permitted)."""
    target = np.asarray(target)
    assert target.shape == (4,)
    options = []
    if len(set(target)) == 1:
        options.append((0, 0, 0, np.zeros((4, 2), dtype=int)))
    for col in range(2):
        for second in itertools.product((0, 1), repeat=2):
            mask = np.zeros((4, 2), dtype=int)
            mask[:, col] = 1
            mask[:, 1-col] = np.asarray(second)[LABELS[:, col]]
            # Purchased label indices define the partition. For each leaf,
            # all unseen labels must give the identical target.
            obs = np.where(mask, LABELS, -1)
            legal = all(len(set(target[(obs == leaf).all(axis=1)])) == 1
                        for leaf in obs)
            if legal:
                options.append((col+1, *second, mask))
    assert options             # Paying for both always gives an exact tree.
    return options


def equivalence(flows, rho, target):
    """Same branch, reachable state/action mass, or only the first action."""
    idx = C % 3 == rho
    first = idx & (T == 0) & (K == 0) & (R == 2)
    z = flows[:, first].reshape(len(flows), N//3, 5)
    a = z.argmax(-1)
    np.testing.assert_allclose(z, np.eye(5)[a], atol=TOL, rtol=0)
    assert (a == a[:, :1]).all()
    # Use tolerance with explicit representatives to avoid label ordering
    # artifacts. State/action occupancy includes all reachable states of
    # all four true occupancy profiles for this known persistence.
    group = {}
    for k in range(len(flows)):
        group[k] = next((g for g in range(k)
                         if np.allclose(flows[k, idx], flows[g, idx],
                                        atol=TOL, rtol=0)), k)
    assert all((group[i] == group[j]) ==
               np.allclose(flows[i, idx], flows[j, idx], atol=TOL, rtol=0)
               for i in group for j in group)
    return {"branch": target,
            "reachable_flow": np.asarray([group[k] for k in target]),
            "first_action": a[target, 0]}


def order_cost(data, fee_B, fee_S, p_B, p_staff):
    """Minimum fee conditional on information and quote known ex ante."""
    # p_B and p_staff are marginal probabilities of high report labels. Any
    # correlation between report labels leaves these linear costs unchanged.
    joint = (np.where(LABELS[:, 0], p_B, 1-p_B)
             * np.where(LABELS[:, 1], p_staff, 1-p_staff))
    # First + conditional second => the count for a report depends only on
    # the other label (or is identically one). Independence need not hold.
    buying = np.stack([item[-1] for item in data])
    by_order = buying[:, :, 0] * fee_B + buying[:, :, 1] * fee_S
    fee = by_order @ joint
    n = buying.sum(axis=2) @ joint
    best_fee = fee.min()
    tied = np.flatnonzero(fee <= best_fee + TOL)
    chosen = min(tied, key=lambda i: (n[i], *data[i][:-1]))
    return best_fee, n[chosen], data[chosen][0], len(tied)


def certificate():
    rules = pd.read_csv(D / "signal_attribution/switches.csv")
    rows, trials, trees = [], [], {}
    for seed in OLD + NEW:
        flow = branches(seed, .09)
        for b in QUOTES:
            for j, rho in enumerate(rhos):
                s = rules.loc[(rules.seed == seed) & (rules.build == b)
                              & (rules.rho == rho)].sort_values(["label_B", "label_S"])
                np.testing.assert_array_equal(s[["label_B", "label_S"]], LABELS)
                target = s.both_branch.to_numpy(int)
                assert (target == s.adaptive_branch.to_numpy(int)).all()
                match = equivalence(flow, j, target)
                for mode, q in match.items():
                    key = seed, b, rho, mode
                    options = exact_trees(q)
                    trees[key] = options
                    n = len(set(q))
                    f0 = n == 1
                    # For a nonconstant two-class target with one exception,
                    # each order can stop after exactly one result only.
                    counts = pd.Series(q).value_counts()
                    assert counts.tolist() == ([4] if f0 else [3, 1])
                    exceptional = -1 if f0 else np.flatnonzero(q == counts.index[1])[0]
                    assert n == (1 if f0 else 2)
                    actual_first = 0 if s.start.iloc[0] == "neither" else 1
                    actual_mask = s[["bought_B", "bought_staff"]].to_numpy(int)
                    assert any(o == actual_first and np.array_equal(m, actual_mask)
                               for o, _, _, m in options)
                    fee, expected, _, tied = order_cost(options, FEE, FEE, .5, .5)
                    np.testing.assert_allclose(fee, FEE * actual_mask.sum()/4, atol=TOL, rtol=0)
                    assert abs(expected - (0. if f0 else 1.5)) <= TOL
                    assert tied == (1 if f0 else 2)
                    rows.append(dict(seed=seed, build=b, rho=rho, equivalence=mode,
                                     classes=n, target="|".join(map(str, q)),
                                     exceptional_B=-1 if f0 else LABELS[exceptional, 0],
                                     exceptional_staff=-1 if f0 else LABELS[exceptional, 1],
                                     exact_structures=len(options),
                                     equal_fee_min=fee, equal_fee_ties=tied,
                                     expected_min_orders=expected))
                    for o, low, high, m in options:
                        trials.append(dict(seed=seed, build=b, rho=rho, equivalence=mode,
                                           order=FIRST[o], second_if_low=low,
                                           second_if_high=high, expected_B=m[:, 0].mean(),
                                           expected_staff=m[:, 1].mean(),
                                           purchased="|".join("".join(map(str, a)) for a in m)))
    case = pd.DataFrame(rows)
    for mode, data in case.groupby("equivalence"):
        assert len(data) == 90
        assert data.classes.value_counts().to_dict() == {2: 72, 1: 18}
        assert data.exact_structures.value_counts().to_dict() == {4: 72, 9: 18}
        # Requiring the exact continuation does not increase needed queries.
        counts = data.exceptional_B.value_counts().to_dict()
        assert counts == {0: 62, -1: 18, 1: 10}
        assert np.isclose(data.expected_min_orders.mean(), 1.2)
    return case, pd.DataFrame(trials), trees


def fees_and_priors(trees):
    rows = []
    options = [data for key, data in trees.items() if key[-1] == "branch"]
    # FEE_S=0 is the reciprocal extreme; the same absolute FEE elsewhere.
    prices = [(FEE*ratio, FEE, p, truth)
              for ratio, p, truth in ECO_GRID] + [(FEE, 0., .5, .5), (0., 0., .5, .5)]
    for b, s, p_B, p_high_staffing in prices:
        p_staff = .2 + .6*p_high_staffing
        r = np.asarray([order_cost(o, b, s, p_B, p_staff) for o in options])
        mean_fee = r[:, 0].mean()
        baseline = .8*(b+s)
        rows.append(dict(fee_B=b, fee_staff=s, p_B_high=p_B,
                         p_staff_high=p_staff, cost=mean_fee, parallel_cost=baseline,
                         parallel_saving=(1-mean_fee/baseline) if baseline else np.nan,
                         expected_orders=r[:, 1].mean(),
                         choose_none=int((r[:, 2] == 0).sum()),
                         choose_B=int((r[:, 2] == 1).sum()),
                         choose_staff=int((r[:, 2] == 2).sum()),
                         tied_cases=int((r[:, 3] > 1).sum())))
    return pd.DataFrame(rows)


def order_timeout():
    """Both orders reproduce the target if timely, but differ if delayed."""
    env = models()
    rows = []
    for b in QUOTES:
        for seed in OLD + NEW:
            flow = branches(seed, b)
            valuation = {k: values(m, flow) for k, m in env[b].items()}
            from sequential_reports import CAL
            q, mass, gross = entries([valuation[k] for k in CAL])
            policy = menu((q, mass, gross), FEE, FEE)
            target = q["both"]
            assert (target == policy["adaptive"][0]).all()
            for name, col, fallback in [("B_first", 0, "occupancy"),
                                       ("staff_first", 1, "staff")]:
                late = target.copy()
                purchase = np.zeros((4, 3, 2), dtype=int)
                parallel = np.zeros_like(purchase)
                start = np.full(3, "neither", dtype=object)
                for j in range(3):
                    if len(set(target[:, j])) == 1:
                        assert (target[:, j] == q["neither"][:,j]).all()
                        continue
                    start[j] = name
                    parallel[:, j, :] = 1
                    purchase[:, j, col] = 1
                    for result in range(2):
                        idx = LABELS[:, col] == result
                        if len(set(target[idx, j])) > 1:
                            purchase[idx, j, 1-col] = 1
                            late[idx, j] = q[fallback][idx, j]
                            assert len(set(late[idx, j])) == 1
                    # For a second late result, the choice must not depend on
                    # either the actual result or future economic performance.
                    for label in range(4):
                        alt = label ^ (1 if col == 0 else 2)
                        assert late[label, j] == late[alt, j]
                        np.testing.assert_array_equal(purchase[label, j], purchase[alt, j])
                if col == 0:
                    np.testing.assert_array_equal(purchase, policy["adaptive"][1])
                blind = policy["neither"]
                for d, e in TEST:
                    args = valuation[d, e], d, .8, FEE, FEE, blind
                    a = score((target, purchase, None, start), *args)
                    z = score((late, purchase, None, start), *args)
                    base = score((target, parallel, None, start), *args)
                    np.testing.assert_allclose([a["gross"], a["service"]],
                                               [base["gross"], base["service"]], atol=TOL, rtol=0)
                    rows.append(dict(first=name, seed=seed, build=b, deploy=d,
                                     extra=e, total_fees=a["fees"], on_time=a["npv"],
                                     second_late=z["npv"], parallel=base["npv"],
                                     service=a["service"], late_service=z["service"],
                                     late_blind_breaches=z["blind_losses"],
                                     late_label_breaches=z["conditional_losses"]))
    detail = pd.DataFrame(rows)
    summary = []
    original = pd.read_csv(D / "case_balance/cutoff.csv")
    original = original.loc[original.seed != "DP"].copy()
    original["seed"] = original.seed.astype(int)
    keys = ["seed", "build", "deploy", "extra"]
    x = detail.loc[detail["first"] == "B_first"].merge(original, on=keys,
                                                        validate="one_to_one")
    assert len(x) == 360
    np.testing.assert_allclose(x[["on_time", "second_late", "service", "late_service_x"]],
                               x[["adaptive", "miss", "on_time_service", "late_service_y"]],
                               atol=TOL, rtol=0)
    for name, rows in detail.groupby("first"):
        for build, sub in [("all", rows), *[(str(b), x) for b, x in rows.groupby("build")]]:
            saving = (sub.on_time-sub.parallel).mean()
            loss = (sub.on_time-sub.second_late).mean()
            summary.append(dict(first=name, build=build,
                                reports=sub.total_fees.mean()/FEE,
                                gain_on_time=saving, second_late_loss=loss,
                                req_on_time=(1-saving/loss) if loss > TOL else np.nan,
                                gain_at_90pct=saving-.1*loss,
                                service_with_all_late_pp=100*(sub.late_service-sub.service).mean(),
                                failed_settings=int((sub.late_blind_breaches>0).sum()),
                                failed_labels=int((sub.late_label_breaches>0).sum())))
    s = pd.DataFrame(summary)
    a = s[s.build == "all"]
    np.testing.assert_allclose(a.reports, 1.2, atol=TOL, rtol=0)
    np.testing.assert_allclose(a.gain_on_time, .0001, atol=TOL, rtol=0)
    return detail, s


def run():
    cells, exact, trees = certificate()
    schedule = fees_and_priors(trees)
    detail, deadlines = order_timeout()
    return dict(cells=cells, exact_trees=exact, prices_priors=schedule,
                delay_detail=detail, delay_summary=deadlines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = run()
    if not args.verify:
        OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in result.items():
        path = OUT / (name + ".csv")
        if args.verify:
            saved = pd.read_csv(path, dtype={c:str for c in ("target","purchased")
                                             if c in frame.columns})
            pd.testing.assert_frame_equal(frame, saved, check_dtype=False,
                                          rtol=1e-9, atol=1e-10)
        else:
            frame.to_csv(path, index=False, float_format="%.13g")
    print(result["delay_summary"].to_string(index=False))
    print("Verified" if args.verify else "Wrote", len(result), "certificate tables")
