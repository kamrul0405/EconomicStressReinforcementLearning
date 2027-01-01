"""Policy choice before report acquisition, allowing for delays.

All choices are selected on the original calibration sample only. See
order_policy_protocol.md. Testing analytically integrates labels, delivery,
and economic scenarios, using frozen operating plans and no new PPO fits.
"""
import argparse
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from audit_information import rhos
from cutoff_risk import lose_second
from sequential_reports import (ARMS, CAL, D, LABELS, N, OLD, NEW, QUOTES, TEST,
                                branches, entries, menu, models, probs, score, values)

OUT = D / "order_policy"
FEE = .00025
P_CAL = .9
TOL = 1e-9
ARRIVAL = [0., .8, .9, 1.]
B_PRIOR = [.2, .5, .8]
S_PRIOR = [.25, .5, .75]
SET = ["seed", "build", "deploy", "extra"]
RULES = ("neither", "fixed", "parallel", "original", "mixed")


@dataclass
class Rule:
    timely: np.ndarray
    late: np.ndarray
    buy: np.ndarray
    initial: np.ndarray
    # True only when a *second staged* report is purchased. Parallel never
    # incurs late risk. All other first/only reports are assumed timely.
    risk: np.ndarray


def stage(mat, weights, gross, first, probability):
    """Second-order decision conditional on the first report and known rho."""
    initial = "start_B" if first == "occupancy" else "start_S"
    col = 0 if first == "occupancy" else 1
    follow = np.zeros((4, 3), dtype=bool)
    for value in range(2):
        use = np.asarray([y[col] == value for y in LABELS])
        w = weights[use]
        delta = np.sum(w * (gross["both"][use] - gross[first][use]), axis=0) / w.sum(0)
        follow[use] = probability * delta > FEE + TOL
    bought = np.zeros((4, 3, 2), dtype=int)
    bought[:, :, col] = 1
    bought[:, :, 1-col] = follow
    q = np.where(follow, mat["both"], mat[first])
    return Rule(q, mat[first].copy(), bought, np.full(3, initial), follow)


def static(mat, first):
    bought = np.broadcast_to({"neither": [0, 0], "occupancy": [1, 0],
                              "staff": [0, 1], "both": [1, 1]}[first], (4, 3, 2))
    return Rule(mat[first], mat[first], bought, np.full(3, first),
                np.zeros((4, 3), dtype=bool))


def cal_value(rule, cal, prob):
    """Compute calibrated expected net value per known persistence directly."""
    net = np.zeros(3)
    orders = np.zeros(3)
    ctx = np.arange(N)
    for (dep, e), (cash, service, _) in zip(CAL, cal):
        _, w = probs(dep, True, .8)
        w = w / (4 * len(CAL))
        j = ctx % 3
        q, late, fees = rule.timely[:, j], rule.late[:, j], rule.buy[:, j].sum(-1)
        p = np.where(rule.risk[:, j], prob, 1.)
        x = p * cash[q, ctx] + (1-p) * cash[late, ctx] - FEE*fees
        net += np.sum(w*x, axis=0).reshape(4, 3).sum(axis=0)
        orders += np.sum(w*fees, axis=0).reshape(4, 3).sum(axis=0)
    return net, orders


def choose(candidates, cal, p):
    # Fixed insertion order is the registered tie breaker.
    names = list(candidates)
    outcome = [cal_value(x, cal, p) for x in candidates.values()]
    result = []
    for j in range(3):
        net = np.asarray([x[0][j] for x in outcome])
        orders = np.asarray([x[1][j] for x in outcome])
        ok = np.flatnonzero(net >= net.max() - TOL)
        result.append(names[min(ok, key=lambda i: orders[i])])
    return Rule(*(np.stack([getattr(candidates[name], field)[:, j]
                            for j, name in enumerate(result)], axis=1)
                  for field in ("timely", "late", "buy")),
                np.asarray(result),
                np.stack([candidates[name].risk[:, j] for j, name in enumerate(result)], axis=1))


def check_rule(p, cal, blind):
    """No initial steering by label; late choice cannot use untimely labels."""
    for j, name in enumerate(p.initial):
        for y, (b, s) in enumerate(LABELS):
            for col in (0, 1):
                alt = y ^ (2 if col == 0 else 1)
                if p.buy[y, j, col] == 0:
                    assert p.timely[y, j] == p.timely[alt, j]
                    assert p.late[y, j] == p.late[alt, j]
                    np.testing.assert_array_equal(p.buy[y, j], p.buy[alt, j])
                    assert p.risk[y, j] == p.risk[alt, j]
                if p.risk[y, j] and ((name == "start_B" and col == 1) or
                                     (name == "start_S" and col == 0)):
                    # Every outcome of a possible second label must cause
                    # the same purchase and fallback if that result is late.
                    assert p.risk[alt, j]
                    assert p.late[y, j] == p.late[alt, j]
                    np.testing.assert_array_equal(p.buy[y, j], p.buy[alt, j])
                if not p.risk[y, j]:
                    assert p.timely[y, j] == p.late[y, j]
        for y in range(4):
            if name == "start_B":
                assert p.buy[y, j, 0] == 1
                assert p.risk[y, j] == p.buy[y, j, 1]
            elif name == "start_S":
                assert p.buy[y, j, 1] == 1
                assert p.risk[y, j] == p.buy[y, j, 0]
            else:
                np.testing.assert_array_equal(p.buy[y, j], p.buy[0, j])
                assert not p.risk[y, j]
    ctx = np.arange(N)
    for (dep, e), (cash, service, _) in zip(CAL, cal):
        _, w = probs(dep, True, .8)
        base = service[blind.timely[0, ctx%3],ctx]
        for a in (p.timely, p.late):
            loss = (service[a[:, ctx%3], ctx] - base)[w > 0]
            assert loss.min() >= -1e-9


def build_policies(v):
    cal = [v[k] for k in CAL]
    mat, weight, gross = entries(cal)
    old = menu((mat, weight, gross), FEE, FEE)
    plain = {name:static(mat, name) for name in ARMS}
    candidate = {**plain, "start_B":stage(mat, weight, gross, "occupancy", P_CAL),
                 "start_S":stage(mat, weight, gross, "staff", P_CAL)}
    best = choose(candidate, cal, P_CAL)
    # At p=1 we reproduce the original expected-value optimisation. Ties
    # can name an always-ordered two-report tree differently.
    p1 = {**plain, "start_B":stage(mat, weight, gross, "occupancy", 1.),
          "start_S":stage(mat, weight, gross, "staff", 1.)}
    full = choose(p1, cal, 1.)
    original_choice = old["adaptive"]
    q, bought, _, start = original_choice
    risks = (bought.sum(-1) == 2) & np.isin(start, ["start_B", "start_S"])[None, :]
    original = Rule(q, lose_second(old)[0], bought, start, risks)
    np.testing.assert_allclose(cal_value(full, cal, 1.)[0],
                               cal_value(original, cal, 1.)[0], atol=TOL, rtol=0)
    fixed_q, fixed_buy, _, fixed_order = old["fixed"]
    fixed = Rule(fixed_q, fixed_q, fixed_buy, fixed_order, np.zeros_like(risks))
    # Reconcile the prospectively selected static comparator.
    np.testing.assert_allclose(cal_value(choose(plain, cal, P_CAL),cal,P_CAL)[0],
                               cal_value(fixed,cal,P_CAL)[0], atol=TOL, rtol=0)
    gate = (mat["both"] != mat["neither"]).any(0)
    mask = np.broadcast_to(gate[None, :, None], (4, 3, 2)).astype(int)
    parallel = Rule(mat["both"], mat["both"], mask, np.where(gate, "both", "neither"),
                    np.zeros_like(risks))
    policies = dict(neither=plain["neither"], fixed=fixed, parallel=parallel,
                    original=original, mixed=best)
    optimum = cal_value(best,cal,P_CAL)[0]
    for name, rule in policies.items():
        check_rule(rule, cal, plain["neither"])
        assert (optimum >= cal_value(rule,cal,P_CAL)[0]-TOL).all()
    # Every considered action must obey the calibration floor, not merely
    # the one chosen by the optimisation.
    for rule in candidate.values():
        check_rule(rule, cal, plain["neither"])
    return policies


def case(rule, v, dep, p, p_B, blind):
    cash, service, load = v
    _, mass = probs(dep, True, .8)
    ctx = np.arange(N)
    # Within an economic case, give high B occupancy its hypothetical
    # probability. A occupancy and demand persistence stay uniform.
    w = np.where((ctx//3)%2==1, p_B, 1-p_B)/6
    np.testing.assert_allclose(w.sum(), 1., atol=1e-12, rtol=0)
    q, l, buys = rule.timely[:, ctx%3], rule.late[:, ctx%3], rule.buy[:, ctx%3].sum(-1)
    pt = np.where(rule.risk[:, ctx%3], p, 1.)
    primary, fallback = service[q, ctx], service[l, ctx]
    expected = np.sum(mass * (pt*primary+(1-pt)*fallback), axis=0)
    base = service[blind.timely[0, ctx%3], ctx]
    dc = (expected-base)/load
    primary_diff = (primary-base[None,:])/load
    fallback_diff = (fallback-base[None,:])/load
    primary_loss = (primary_diff < -1e-8) & (mass*pt>0)
    fallback_loss = (fallback_diff < -1e-8) & (mass*(1-pt)>0)
    q_gross = pt*cash[q,ctx]+(1-pt)*cash[l,ctx]
    gross = np.sum(q_gross*mass*w)
    fees = FEE*np.sum(buys*mass*w)
    total = np.sum(load*w)
    return dict(net=gross-fees, gross=gross, fees=fees, served=expected@w, demand=total,
                service=expected@w/total,
                context_losses=int((dc < -1e-8).sum()),
                label_losses=int((primary_loss|fallback_loss).sum()),
                conditional_late_losses=int(fallback_loss.sum()),
                worst_context_pp=100*dc.min(),
                min_event_pp=100*min(primary_diff[mass*pt>0].min(initial=0.),
                                  fallback_diff[mass*(1-pt)>0].min(initial=0.)))


def run_cases():
    rows, rules = [], []
    env = models()
    for b in QUOTES:
        for seed in OLD+NEW+["DP"]:
            flow = branches(seed,b)
            v = {k:values(x, flow) for k,x in env[b].items()}
            mapped = build_policies(v)
            for name, rule in mapped.items():
                for i,(bl, sl) in enumerate(LABELS):
                    for j,rho in enumerate(rhos):
                        rules.append(dict(seed=str(seed),build=b,rule=name,rho=rho,
                                          label_B=bl,label_staff=sl,first=rule.initial[j],
                                          bought_B=rule.buy[i,j,0],bought_staff=rule.buy[i,j,1],
                                          timely=rule.timely[i,j],late=rule.late[i,j],
                                          risk=int(rule.risk[i,j])))
                for d,e in TEST:
                    for p in ARRIVAL:
                        for prior in (B_PRIOR if p==P_CAL else [.5]):
                            outcome = case(rule, v[d,e], d, p, prior, mapped["neither"])
                            rows.append(dict(seed=str(seed),build=b,deploy=d,extra=e,timeliness=p,
                                             p_B=prior,rule=name,**outcome))
    return pd.DataFrame(rows), pd.DataFrame(rules)


def reconcile(x):
    # Independent checks using the upstream fully timely and fully late
    # values, not merely comparison of two aggregate means.
    ref = pd.read_csv(D/"case_balance/cutoff.csv",dtype={"seed":str})
    for p in (0.,1.):
        orig = x[(x.rule=="original")&(x.timeliness==p)&(x.p_B==.5)]
        check = orig.merge(ref,on=SET,validate="one_to_one")
        assert len(check) == 396
        np.testing.assert_allclose(check.net, check["adaptive" if p==1 else "miss"],
                                   atol=1e-10,rtol=0)
        np.testing.assert_allclose(check.service,check["on_time_service" if p==1 else "late_service"],
                                   atol=1e-10,rtol=0)
    for name in ("neither","fixed"):
        static_case = x[(x.rule==name)&(x.timeliness==1.)&(x.p_B==.5)]
        check = static_case.merge(ref,on=SET,validate="one_to_one")
        np.testing.assert_allclose(check.net,check[name],atol=1e-10,rtol=0)


def summarise(x):
    x = x.copy()
    x["alg"] = np.where(x.seed=="DP","DP","PPO")
    rows = []
    for (alg,p,b_prior,name), g in x.groupby(["alg","timeliness","p_B","rule"]):
        priors = S_PRIOR if p==P_CAL else [.5]
        for s_prior in priors:
            for quote, sub in [("all",g), *[(str(b),z) for b,z in g.groupby("build")]]:
                # There are two d levels on each side of .1.
                weight = np.where(sub.deploy<.1,1-s_prior,s_prior)
                weight = weight / weight.sum()
                arr = {key:sub[key]@weight for key in ("net","gross","fees","served","demand")}
                arr["service"] = arr.pop("served")/arr.pop("demand")
                rows.append(dict(algorithm=alg,timeliness=p,p_B=b_prior,p_staff=s_prior,build=quote,
                                 rule=name,**arr,
                                 expected_breach_cases=int((sub.context_losses>0).sum()),
                                 conditional_breach_cases=int((sub.label_losses>0).sum()),
                                 late_breach_cases=int((sub.conditional_late_losses>0).sum()),
                                 worst_context_pp=sub.worst_context_pp.min(),
                                 worst_event_pp=sub.min_event_pp.min()))
    s=pd.DataFrame(rows)
    idx = ["algorithm","timeliness","p_B","p_staff","build"]
    z=s.set_index(idx+["rule"]).sort_index()
    for name in RULES[:-1]:
        baseline=z.xs(name,level="rule")[["net","service"]]
        z=z.join(baseline.rename(columns={"net":f"net_{name}","service":f"service_{name}"}))
        z[f"gain_{name}"]=z.net-z.pop(f"net_{name}")
        z[f"servicepp_{name}"]=100*(z.service-z.pop(f"service_{name}"))
    return z.reset_index()


def run():
    detail, rules = run_cases()
    reconcile(detail)
    s = summarise(detail)
    assert len(detail) == 396*len(RULES)*6
    assert len(rules) == 33*len(RULES)*12
    # Compare across held-out economic settings after averaging paired seeds.
    nom = detail.query("timeliness==.9 and p_B==.5").copy()
    nom["algorithm"]=np.where(nom.seed=="DP","DP","PPO")
    rows=[]
    for alg,g in nom.groupby("algorithm"):
        x=g.groupby(["build","deploy","extra","rule"])[["net","service"]].mean().unstack("rule")
        for comp in RULES[:-1]:
            delta=x["net"]["mixed"]-x["net"][comp]
            svc=100*(x["service"]["mixed"]-x["service"][comp])
            for (b,d,e),z in delta.items():
                rows.append(dict(algorithm=alg,comparator=comp,build=b,deploy=d,extra=e,
                                 gain=z,service_pp=svc[b,d,e]))
    settings=pd.DataFrame(rows)
    return dict(frozen_rules=rules,detail=detail,summary=s,settings=settings)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    result=run()
    if not args.verify:
        OUT.mkdir(exist_ok=True, parents=True)
    for name,frame in result.items():
        path=OUT/(name+".csv")
        if args.verify:
            pd.testing.assert_frame_equal(frame,pd.read_csv(path,dtype={"seed":str}),
                                          check_dtype=False,rtol=1e-9,atol=1e-10)
        else:
            frame.to_csv(path,index=False,float_format="%.13g")
    s=result["summary"].query("build=='all' and timeliness==.9 and p_B==.5 and p_staff==.5")
    print(s[["algorithm","rule","fees","gain_neither","gain_fixed","gain_parallel","gain_original",
             "expected_breach_cases","conditional_breach_cases"]].to_string(index=False))
    print("Verified" if args.verify else "Wrote",len(result),"order-policy tables")
