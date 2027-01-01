"""Attribute the sequential-report result to orders, fees and service.

Post-hoc evaluation, not a new fit. Run from research/distress with --verify
to compare a fresh replay of saved policies to the published CSVs.
"""
import argparse

import numpy as np
import pandas as pd

from access_floor import C, K, N, P, R, T, U, g, setup
from audit_information import rhos
from sequential_reports import D, LABELS, NEW, OLD, QUOTES, TEST, branches

OUT = D / "signal_attribution"
FEE = 0.00025
TOL = 1e-10
RULES = ("adaptive", "fixed", "both", "neither")
ACTIONS = ("wait", "expand_A", "expand_B", "hire_A", "hire_B")
# The nominal reports and placebos are all current (age zero), before the
# first investment. Chance labels are fresh independent fair coin tosses.
SIGNALS = {"current": (1., .8), "random_staff": (1., .5),
           "random_B": (.5, .8), "random_both": (.5, .5)}
# Discounted amounts in model units. Each item is signed as a cash flow.
CASH = ["capacity_cash", "served_cash", "emergency_cash", "transfer_cash"]
INDEX = ["seed", "build", "deploy", "extra", "rule"]


def read_rules():
    frozen = pd.read_csv(D / "sequential_reports/rules.csv")
    rows = frozen.loc[(frozen.fee_B == FEE) & (frozen.fee_S == FEE)
                      & (frozen.seed != "DP") & frozen.rule.isin(RULES)].copy()
    rows["seed"] = rows.seed.astype(int)
    return rows.set_index(["seed", "build", "rule", "label_B", "label_S", "rho"],
                          verify_integrity=True).sort_index()


def choices(saved, seed, build, flows):
    """Recover selections by label pair and persistence, and actual actions."""
    table = {}
    first_step = (T == 0) & (K == 0) & (R == 2)
    # Integrate over five actions at the initial state. No occupancy
    # dependence is permitted within a branch for a given persistence.
    action_mass = flows[:, first_step].reshape(len(flows), N, len(ACTIONS))
    actions = action_mass.argmax(-1)
    np.testing.assert_allclose(action_mass, np.eye(5)[actions], atol=TOL, rtol=0)
    np.testing.assert_array_equal(actions, actions[:, np.arange(N) % 3])
    rows = []
    idx = pd.MultiIndex.from_tuples([(b, s, j) for b, s in LABELS for j in range(3)])
    for rule in RULES:
        q = saved.loc[(seed, build, rule)].loc[idx]
        branch = q.branch.to_numpy().reshape(4, 3)
        bought = q[["buy_B", "buy_S"]].to_numpy().reshape(4, 3, 2)
        # The initial purchase cannot use either result. The package
        # selected before seeing labels is invariant across both labels.
        start = q["first"].to_numpy().reshape(4, 3)
        assert (start == start[0]).all()
        if rule != "adaptive":
            assert (bought == bought[0]).all()
        for y, (b, s) in enumerate(LABELS):
            for j in range(3):
                for field in (0, 1):
                    if not bought[y, j, field]:
                        alt = y ^ (2 if field == 0 else 1)
                        assert branch[y, j] == branch[alt, j]
                        np.testing.assert_array_equal(bought[y, j], bought[alt, j])
        table[rule] = branch, bought, start
    a, f, both = [table[k] for k in RULES[:3]]
    np.testing.assert_array_equal(a[0], both[0])
    for y, (b, s) in enumerate(LABELS):
        for j, rho in enumerate(rhos):
            rows.append(dict(seed=seed, build=build, rho=rho, label_B=b, label_S=s,
                             start=a[2][y, j], package=f[2][y, j],
                             bought_B=a[1][y, j, 0], bought_staff=a[1][y, j, 1],
                             adaptive_branch=a[0][y, j], fixed_branch=f[0][y, j],
                             both_branch=both[0][y, j],
                             adaptive_action=ACTIONS[actions[a[0][y, j], j]],
                             fixed_action=ACTIONS[actions[f[0][y, j], j]]))
    return table, rows


def ledger(deploy, extra, build):
    """Re-price all state/action flows using the paper's cash identity."""
    cash, served, emergency, regular, cost, load = setup("US", deploy, extra, build)
    emergency = emergency.sum(-1)
    # A site takes transfers only after covering local work. Rebuild this
    # volume directly instead of treating it as a residual in the identity.
    local_demand = load[:, None] * np.array([.6, .4])
    transferred = np.maximum(regular - local_demand, 0.).sum(-1)
    np.testing.assert_allclose(.2 * served - extra * emergency - .05 * transferred,
                               cash, atol=TOL, rtol=0)

    def discounted(x):
        return g ** (T + 1) * (P[C % 3, R] * x[C // 3, K, U]).sum(1)

    return {"capacity_cash": -g ** T * cost[U],
            "served_cash": .2 * discounted(served),
            "emergency_cash": -extra * discounted(emergency),
            "transfer_cash": -.05 * discounted(transferred),
            "served": discounted(served),
            "demand": g ** (T + 1) * (P[C % 3, R] @ load),
            "gross": discounted(cash) - g ** T * cost[U]}


def label_mass(deploy, acc_B, acc_staff):
    profile_B = (np.arange(N) // 3) % 2
    # Only the evaluator can see true staffing. No choice is re-optimised.
    weights = np.stack([np.where(profile_B == b, acc_B, 1 - acc_B)
                        * (acc_staff if s == (deploy >= .1) else 1 - acc_staff)
                        for b, s in LABELS])
    np.testing.assert_allclose(weights.sum(0), 1., rtol=0, atol=TOL)
    return weights


def replay():
    saved = read_rules()
    economic = {(b, d, e): ledger(d, e, b) for b in QUOTES for d, e in TEST}
    rows, switches = [], []
    ctx = np.arange(N)
    for seed in OLD + NEW:
        # PPO controllers are unchanged when only the quote changes. The
        # calibration-selected order and investment branch may still change.
        flows = branches(seed, QUOTES[0])
        for b in QUOTES:
            policies, details = choices(saved, seed, b, flows)
            switches.extend(details)
            for d, e in TEST:
                payouts = {k: np.stack([np.bincount(C, weights=x * amount,
                                                    minlength=N) for x in flows])
                           for k, amount in economic[b, d, e].items()}
                for signal, accuracies in SIGNALS.items():
                    mass = label_mass(d, *accuracies)
                    for rule, (branch, bought, _) in policies.items():
                        pick = branch[:, ctx % 3]
                        fees = FEE * bought[:, ctx % 3].sum(-1)
                        expected = {k: (mass * a[pick, ctx]).sum(0)
                                    for k, a in payouts.items()}
                        expected["fees"] = (mass * fees).sum(0)
                        for j, rho in enumerate(rhos):
                            row = {k: a[j::3].mean() for k, a in expected.items()}
                            rows.append(dict(signal=signal, seed=seed, build=b,
                                             deploy=d, extra=e, rho=rho,
                                             rule=rule, **row))
    x = pd.DataFrame(rows)
    x["net"] = x.gross - x.fees
    np.testing.assert_allclose(x[CASH].sum(axis=1), x.gross, atol=TOL, rtol=0)
    return x, pd.DataFrame(switches)


def crosscheck(x, switches):
    # Check every baseline, not only the comparison or the grand mean.
    data = pd.read_csv(D / "sequential_reports/values.csv", dtype={"seed": str})
    ref = data.loc[(data.fee_B == FEE) & (data.fee_S == FEE)
                   & (data.accuracy == .8) & (data["sample"] == "test")
                   & (data.seed != "DP") & data.rule.isin(RULES)].copy()
    ref["seed"] = ref.seed.astype(int)
    ref = ref.set_index(INDEX, verify_integrity=True).sort_index()
    y = x[x.signal == "current"].groupby(INDEX).mean(numeric_only=True)
    assert len(y) == 1440 and y.index.equals(ref.index)
    for key in ("gross", "fees", "net", "service"):
        a = y.served / y.demand if key == "service" else y[key]
        np.testing.assert_allclose(a, ref["npv" if key == "net" else key],
                                   atol=TOL, rtol=0)
    assert len(switches) == 360
    start = switches.groupby(["seed", "build", "rho"])
    assert len(start) == 90 and (start.start.nunique() == 1).all()
    assert (start.start.first() == "neither").sum() == 18
    buy = switches[switches.start == "start_B"]
    assert len(buy) == 288 and (buy.bought_B == 1).all()
    # With B observed first, buying the second signal must not depend on it.
    by_B = buy.groupby(["seed", "build", "rho", "label_B"]).bought_staff
    assert (by_B.nunique() == 1).all()
    by_order = by_B.first().unstack("label_B")
    assert (by_order.sum(axis=1) == 1).all() and by_order[0].sum() == 62
    changed = switches[switches.adaptive_branch != switches.fixed_branch]
    assert len(changed) == 10 and changed.seed.nunique() == 10
    assert ((changed.build == .09) & (changed.rho == 0)
            & (changed.label_B == 0) & (changed.label_S == 0)
            & (changed.fixed_action == "expand_B")
            & (changed.adaptive_action == "wait")).all()


def contrasts(x, keys):
    """Difference of pooled services; never average ratios across rhos."""
    z = x.groupby(keys + ["rule"])[CASH + ["gross", "fees", "net",
                                           "served", "demand"]].mean()
    a = z.xs("adaptive", level="rule")
    parts = []
    for other in RULES[1:]:
        base = z.xs(other, level="rule")
        np.testing.assert_allclose(a.demand, base.demand, atol=TOL, rtol=0)
        delta = a - base
        delta["service_pp"] = 100 * delta.served / a.demand
        delta["fees_saved"] = -delta.pop("fees")
        delta["comparator"] = other
        delta = delta.drop(columns="demand")
        np.testing.assert_allclose(delta.net, delta.gross + delta.fees_saved,
                                   atol=TOL, rtol=0)
        if other == "both":
            np.testing.assert_allclose(delta[["gross", "served"]], 0., atol=TOL)
        parts.append(delta.reset_index())
    return pd.concat(parts, ignore_index=True)


def run():
    x, rules = replay()
    crosscheck(x, rules)
    nominal = x[x.signal == "current"]
    setting = contrasts(nominal, ["build", "deploy", "extra"])
    cell = contrasts(nominal, ["build", "rho"])
    summary = contrasts(x, ["signal"])
    # Reprice the original rule, without redesigning it under lower fees.
    summary["net_if_fees_waived"] = summary.gross
    # lambda is an ADDITIONAL value per unserved unit. Missed contribution
    # is already included. Choices are not re-optimised at these prices.
    for penalty, name in [(.20, "net_shadow_020"), (.34, "net_shadow_034")]:
        summary[name] = summary.net + penalty * summary.served
    summary["shadow_tie"] = (-summary.net / summary.served.where(
        summary.served.abs() > TOL)).where(summary.net * summary.served < -TOL)
    fixed = setting[setting.comparator == "fixed"]
    assert (fixed.net > TOL).sum() == 33 and (fixed.net < -TOL).sum() == 3
    assert ((fixed.gross.abs() <= TOL) & (fixed.net > TOL)).sum() == 24
    assert (fixed.service_pp < -TOL).sum() == 9
    assert (fixed.service_pp > TOL).sum() == 0
    return {"switches": rules, "settings": setting, "quote_persistence": cell,
            "sensitivity": summary}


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
            pd.testing.assert_frame_equal(frame, pd.read_csv(path), check_dtype=False,
                                          rtol=1e-9, atol=1e-10)
        else:
            frame.to_csv(path, index=False, float_format="%.13g")
    print(result["sensitivity"].to_string(index=False))
    print("Verified" if args.verify else "Wrote", len(result), "attribution tables")
