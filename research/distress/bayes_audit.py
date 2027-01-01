"""Exact reliability learning for a single possible staffing report.

Run from research/distress. See bayes_audit_protocol.md (design) and
bayes_audit.md (results and interpretation). There are no hospital audit data.
"""
import argparse
import itertools
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import beta, betabinom

from sequential_reports import ARMS, FEES, LABELS, entries, menu, score
from staff_value import (CAL, TEST, QUOTES, OLD, NEW, D, N, models, branches,
                         values, select)

OUT = D / 'bayes_audit'
PRICE = .00025
BASE = .8
EPS = 1e-9
PRIORS = {'uniform': (1, 1), 'jeffreys': (.5, .5), 'cautious': (3, 3),
          'nominal': (4, 1)}
RECORDS = [(0, 0), (4, 5), (8, 10), (40, 50), (80, 100)]
ADDITIONAL = (1, 5, 20, 50)
SEEDS = OLD + NEW + ['DP']
ROWS = list(itertools.product(SEEDS, QUOTES, range(3)))
GROUPS = {'PPO': slice(0, -9), 'DP': slice(-9, None)}
# True classes are balanced on each grid. Observed labels need not be.
# Mix compatible full-label cells over labels hidden under each package.
PURCHASES = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], int)
LABEL = np.array(LABELS)
SAME = ((LABEL[:, None] == LABEL[None, :])[None] |
        ~PURCHASES.astype(bool)[:, None, None, :]).all(-1)
R = np.arange(len(ROWS))[:, None]
Y = np.arange(4)[None, :]
REPORTS = ['neither', 'both', 'fixed', 'adaptive']


class Plan(NamedTuple):
    branch: np.ndarray  # [seed/quote/persistence, full label]
    buy: np.ndarray     # [seed/quote/persistence, full label, report]
    first: np.ndarray   # acquisition strategy before either result


class Grid(NamedTuple):
    # [incorrect or correct, public row, full label, branch]
    cash: np.ndarray
    service: np.ndarray
    # Minimum service increment in ANY compatible state (not an average).
    floor: np.ndarray


def compile_cell(keys, result, blind):
    """Conditional payoffs given occupancy, potential staff result and correctness.

    Latent class, rather than a potentially faulty report, determines cash flow.
    The two endpoints are analytic components of an expectation; a buyer never
    observes correctness and never chooses an action at these endpoints.
    """
    cash, work, load = [np.stack([result[k][i] for k in keys]) for i in range(3)]
    assert cash.shape[1] in (6, 11) and N == 12
    idx = np.arange(N)
    change = (work - work[:, blind[idx % 3], idx][:, None, :]) / load[:, None]
    # Convert each case to a contribution to that case's served/load ratio.
    ratio = work / load.mean(-1)[:, None, None]
    g = np.array([d >= .1 for d, _ in keys])
    assert 2*g.sum() == len(keys)
    result = np.zeros((3, 2, 3, 4, 11))
    result[2] = -np.inf  # padding: DP has six branches
    for h in range(2):
        for y, (b, s) in enumerate(LABELS):
            rows = (g == s) == bool(h)
            col = (idx // 3) % 2 == b
            for k, field in enumerate((cash, ratio, change)):
                vals = field[rows][:, :, col].reshape(rows.sum(), cash.shape[1], 2, 3)
                val = vals.min((0, 2)) if k == 2 else vals.mean((0, 2))
                result[k, h, :, y, :cash.shape[1]] = val.T
    return result


def compile_market():
    table = models()
    blind, cal, test, reference = [], [], [], []
    for seed, b in itertools.product(SEEDS, QUOTES):
        flow = branches(seed, b)
        result = {k: values(env, flow) for k, env in table[b].items()}
        cases = [result[k] for k in CAL]
        initial = select(cases, False, None)[0][0]
        blind.extend(initial)
        cal.append(compile_cell(CAL, result, initial))
        test.append(compile_cell(TEST, result, initial))
        reference.append((cases, result))
    # Context floors apply to absolute workload in staff_value, not to a
    # relative service percentage. Derive the exact safe set independently.
    safe = []
    for cases, _ in reference:
        initial = select(cases, False, None)[0][0]
        work = np.stack([case[1] for case in cases])
        c = np.arange(N)
        diff = work - work[:, initial[c % 3], c][:, None, :]
        can = np.zeros((4, 3, 4, 11), bool)
        for i, (occ, _) in enumerate(PURCHASES):
            for y, (b, _) in enumerate(LABELS):
                use = (c//3 % 2 == b) if occ else np.ones(N, bool)
                v = diff[:, :, use].reshape(len(CAL), work.shape[1], -1, 3)
                can[i, :, y, :work.shape[1]] = v.min((0, 2)).T >= -EPS
        safe.append(can)
    return (np.asarray(blind), np.concatenate(safe, axis=1),
            Grid(*np.concatenate(cal, axis=2)), Grid(*np.concatenate(test, axis=2)), reference)


def label_law(q):
    """Specificity and sensitivity under an equally likely true class.

    Entry [h, y] is four times Pr(correctness h, potential joint label y).
    In the common reliability case, every full label has probability 1/4.
    """
    rate = np.broadcast_to(q, 2)
    s = LABEL[:, 1]
    weights = np.stack((1-rate[1-s], rate[s]))
    mass = weights.sum(0) / 4
    return weights, mass


def make_buyer(blind, safe, cal):
    """Optimise only against calibration; the stress economics are unavailable."""
    @lru_cache(maxsize=8)
    def terminal(q):
        assert ((np.asarray(q) > 0) & (np.asarray(q) < 1)).all()
        weight, mass = label_law(q)
        cash = np.einsum('hy,huyk->uyk', weight/(4*mass), cal.cash)
        mix = SAME * mass
        mix = mix / mix.sum(-1, keepdims=True)
        v = np.einsum('iyz,uzh->iuyh', mix, cash)
        v -= np.take_along_axis(v, blind[None, :, None, None], axis=-1)
        v[:, R, Y, blind[:, None]] = EPS
        choice = np.where(safe, v, -np.inf).argmax(-1)
        full = cash[R, Y, choice]
        return choice, full, mix, mass

    def buy(q, fb=PRICE, fs=PRICE):
        branch, gross, mix, mass = terminal(q)
        names = ARMS + ['start_B', 'start_S']
        plans = [Plan(branch[i], np.broadcast_to(PURCHASES[i], (*branch[i].shape, 2)),
                      np.full(len(ROWS), i)) for i in range(4)]
        flows = list(gross)
        for i, charge in [(1, fs), (2, fb)]:
            # Value of second report conditional only on the first.
            add = ((gross[3]-gross[i]) @ mix[i].T) > charge + EPS
            plans.append(Plan(np.where(add, branch[3], branch[i]),
                              np.where(add[:, :, None], PURCHASES[3], PURCHASES[i]),
                              np.full(len(ROWS), len(plans))))
            flows.append(np.where(add, gross[3], gross[i]))
        masks = np.array([p.buy for p in plans])
        payoff = (np.array(flows) - masks @ np.array([fb, fs])) @ mass
        counts = masks.sum(-1) @ mass

        def best(options):
            v = payoff[options]
            ties = v >= v.max(0) - EPS
            winner = np.array(options)[np.where(ties, counts[options], 99).argmin(0)]
            row = np.arange(len(ROWS))
            return Plan(np.array([p.branch for p in plans])[winner, row],
                        masks[winner, row], winner)

        winner = dict(zip(names, plans))
        winner['fixed'] = best([0, 1, 2, 3])
        winner['adaptive'] = best([0, 4, 5, 1, 2, 3])
        for key in REPORTS:
            rule = winner[key]
            # Flipping an unpurchased result may never change the order or action.
            for i, flip in [(0, 2), (1, 1)]:
                hidden = rule.buy[:, :, i] == 0
                alt = Y[0] ^ flip
                assert not ((rule.branch[:, alt] != rule.branch) & hidden).any()
                assert not ((rule.buy[:, alt] != rule.buy).any(-1) & hidden).any()
            assert cal.floor[:, R, Y, rule.branch].min() >= -1e-8
        return winner
    return buy


def evaluate(rule, grid, q, fb=PRICE, fs=PRICE):
    """Metrics per public state. Each action was chosen *before* this step."""
    weight, mass = label_law(q)
    def mean(cells):
        v = cells[:, R, Y, rule.branch]
        return np.einsum('hy,huy->u', weight/4, v)
    gross = mean(grid.cash)
    orders = np.einsum('y,uyk->uk', mass, rule.buy)
    fees = orders @ np.array([fb, fs])
    floor = grid.floor[:, R, Y, rule.branch].min((0, 2))
    return dict(npv=gross-fees, gross=gross, fees=fees, service=mean(grid.service),
                occupancy_buys=orders[:, 0], staff_buys=orders[:, 1],
                both_buys=rule.buy.prod(-1) @ mass, service_floor=floor)


def crosscheck(buy, grids, reference):
    """Match the original code path and conditional service checks."""
    fixed = buy(BASE)
    mean = buy(.75)
    # Occupancy first at the old nominal price is a tie-break. Check that
    # both orders select identical full-label operating plans and expected
    # fees in every context where either report is ordered.
    active = fixed['adaptive'].first == 4
    assert active[:-9].sum() == 72 and active[-9:].sum() == 7
    occ, staff = fixed['start_B'], fixed['start_S']
    np.testing.assert_array_equal(occ.branch[active], staff.branch[active])
    np.testing.assert_array_equal(occ.buy[active].sum((1, 2)), staff.buy[active].sum((1, 2)))
    for i, (cases, result) in enumerate(reference):
        span = slice(i*3, i*3+3)
        old = menu(entries(cases), PRICE, PRICE)
        for name in REPORTS:
            rule = fixed[name]
            a, m, _, _ = old[name]
            np.testing.assert_array_equal(rule.buy[span], m.transpose(1, 0, 2))
            np.testing.assert_array_equal(rule.branch[span], a.T)
        for name, occ, reliable in zip(ARMS, (False, True, False, True), (None, None, .75, .75)):
            b = select(cases, False, None)[0]
            actions, labs = select(cases, occ, reliable, blind_choice=b)
            cells = [labs.index((x if occ else -1, y if reliable else -1)) for x, y in LABELS]
            np.testing.assert_array_equal(mean[name].branch[span], actions[cells].T)
        for grid, keys in zip(grids, (CAL, TEST)):
            for name in REPORTS:
                metrics = evaluate(fixed[name], grid, .75)
                raw = [score(old[name], result[k], k[0], .75, PRICE, PRICE, old['neither'])
                       for k in keys]
                fields = [k for k in metrics if k != 'service_floor']
                np.testing.assert_allclose([metrics[k][span].mean() for k in fields],
                                           [np.mean([r[k] for r in raw]) for k in fields],
                                           atol=1e-11, rtol=0)


def describe(policy, grid, q, fb=PRICE, fs=PRICE):
    data = {}
    for name in REPORTS:
        met = evaluate(policy[name], grid, q, fb, fs)
        for model, use in GROUPS.items():
            row = {k: v[use].mean() for k, v in met.items()}
            row['service_floor'] = met['service_floor'][use].min()
            first = policy[name].first[use]
            for i, initial in enumerate(ARMS + ['start_B', 'start_S']):
                row['first_' + initial] = np.mean(first == i)
            data[model, name] = row
    for (model, _), row in data.items():
        row['vs_neither'] = row['npv'] - data[model, 'neither']['npv']
        row['vs_fixed'] = row['npv'] - data[model, 'fixed']['npv']
    return data


def switches(p, old, use):
    # Counts each public seed/quote/persistence cell once, whether or not
    # the changed contingent order would be exercised in a given realisation.
    return dict(plan_change=np.mean((p.buy[use] != old.buy[use]).any((1, 2))),
                branch_change=np.mean((p.branch[use] != old.branch[use]).any(1)),
                first_change=np.mean(p.first[use] != old.first[use]))


def record_plans(label, policies, target):
    for name in REPORTS:
        plan = policies[name]
        for i, (seed, b, j) in enumerate(ROWS):
            row = dict(design=label, seed=str(seed), build=b, rho_index=j, rule=name,
                       first=(ARMS + ['start_B', 'start_S'])[plan.first[i]])
            for y, (bo, st) in enumerate(LABELS):
                row[f'action_plan_{bo}{st}'] = plan.branch[i, y]
                row[f'buy_B_{bo}{st}'], row[f'buy_S_{bo}{st}'] = plan.buy[i, y]
            target.append(row)


def comparison(buy, grids, traces):
    rows = []
    for fb, fs in itertools.product(FEES, repeat=2):
        plug = buy(BASE, fb, fs)
        if fb == fs == PRICE:
            record_plans('plug80', plug, traces)
        for prior, (a, b) in PRIORS.items():
            for k, n in RECORDS:
                aa, bb = a+k, b+n-k
                mean = aa / (aa+bb)
                new = buy(mean, fb, fs)
                if fb == fs == PRICE and prior == 'uniform':
                    record_plans(f'uniform_{k}_of_{n}', new, traces)
                for part, grid in grids.items():
                    old = describe(plug, grid, mean, fb, fs)
                    for mode, policy in [('posterior', new), ('plug80', plug)]:
                        data = describe(policy, grid, mean, fb, fs)
                        for (model, name), value in data.items():
                            delta = value['npv'] - old[model, name]['npv']
                            if part == 'cal':
                                assert delta >= -3*EPS or name == 'neither'
                                if name == 'adaptive' and mode == 'posterior':
                                    assert value['vs_fixed'] >= -2*EPS
                            use = GROUPS[model]
                            # Fixed policies are affine in the true symmetric hit rate.
                            at = {q: evaluate(policy[name], grid, q, fb, fs)['npv'][use].mean()
                                  for q in (0., 1.)}
                            row = dict(prior=prior, k=k, n=n, posterior_q=mean, fee_B=fb,
                                       fee_S=fs, sample=part, algorithm=model, mode=mode,
                                       rule=name, **value, vs_plug=delta,
                                       **switches(policy[name], plug[name], use))
                            for q in (.6, .8, 1.):
                                row[f'net_q{int(q*100)}'] = (1-q)*at[0]+q*at[1]
                            assert abs((1-mean)*at[0]+mean*at[1]-value['npv']) < 1e-12
                            rows.append(row)
    return pd.DataFrame(rows)


def learning(buy, grids):
    """Enumerate every possible verification count; no simulated data draws."""
    rows, path = [], []

    @lru_cache(maxsize=96)
    def state(q):
        policies = buy(q)
        summaries = {part: describe(policies, grid, q) for part, grid in grids.items()}
        return policies, summaries

    for prior, (a, b) in PRIORS.items():
        for k, n in RECORDS:
            aa, bb = a+k, b+n-k
            mean = aa/(aa+bb)
            lo, hi = beta.ppf([.025, .975], aa, bb)
            old, initial = state(mean)
            previous = {}
            for m in ADDITIONAL:
                outcomes = np.arange(m+1)
                prob = betabinom.pmf(outcomes, m, aa, bb)
                qs = (aa + outcomes)/(aa + bb + m)
                np.testing.assert_allclose((prob.sum(), prob@qs), (1., mean), atol=1e-12, rtol=0)
                totals = {}
                for x, q, p in zip(outcomes, qs, prob):
                    new, future = state(float(q))
                    for part, grid in grids.items():
                        for (model, name), nxt in future[part].items():
                            use = GROUPS[model]
                            # Conditional comparison to the old (unrevised) plan;
                            # both evaluated at the SAME updated predictive rate.
                            kept = evaluate(old[name], grid, q)['npv'][use].mean()
                            gain = nxt['npv'] - kept
                            if part == 'cal':
                                assert gain >= -3*EPS
                            details = dict(revised_net=nxt['npv'], unchanged_net=kept,
                                           gain=gain, revised_fees=nxt['fees'],
                                           revised_staff=nxt['staff_buys'],
                                           revised_service=nxt['service'],
                                           **switches(new[name], old[name], use))
                            if prior == 'uniform' and n == 10 and m == 20:
                                path.append(dict(extra_correct=x, weight=p, post_update=q,
                                                 sample=part, algorithm=model, rule=name,
                                                 **details))
                            key = part, model, name
                            subtotal = totals.setdefault(key, dict.fromkeys(details, 0.))
                            for field, v in details.items():
                                subtotal[field] += p*v
                for key, result in totals.items():
                    part, model, name = key
                    base = initial[part][model, name]
                    assert abs(result['unchanged_net'] - base['npv']) < 1e-12
                    if part == 'cal':
                        assert result['gain'] >= previous.get(key, 0.) - 3*EPS
                    if name == 'neither':
                        assert abs(result['gain']) < 1e-12
                    previous[key] = result['gain']
                    rows.append(dict(prior=prior, k=k, n=n, posterior_q=mean,
                                     q_lower=lo, q_upper=hi, additional=m, sample=part,
                                     algorithm=model, rule=name, current_net=base['npv'],
                                     current_staff=base['staff_buys'], **result))
    return pd.DataFrame(rows), pd.DataFrame(path)


def independent_asymmetry(reference, grids, q, policy):
    """Separate route: enumerate latent cases, then call the original buyer.

    Given each true class, pass its reliability to the original evaluator.
    This checks the fast conditional-cell implementation in both directions.
    """
    for i, (cases, result) in enumerate(reference):
        span = slice(i*3, i*3+3)
        blind = select(cases, False, None)[0][0]
        v, work = [np.stack([case[m] for case in cases]) for m in (0, 1)]
        c = np.arange(N)
        delta = work - work[:, blind[c % 3], c][:, None, :]
        probability = np.zeros((4, len(CAL), N))
        for y, (b, s) in enumerate(LABELS):
            for h, (d, _) in enumerate(CAL):
                high = int(d >= .1)
                hit = q[high] if high == s else 1-q[high]
                probability[y, h] = (c//3 % 2 == b) * hit
        assert np.allclose(probability.sum(0), 1.)
        mat = {name: np.zeros((4, 3), int) for name in ARMS}
        gross = {name: np.zeros((4, 3)) for name in ARMS}
        mass = np.zeros((4, 3))
        for y, (b, s) in enumerate(LABELS):
            for j in range(3):
                actual = probability[y] * (c % 3 == j)
                mass[y, j] = actual.sum()/(4*len(CAL))
                for name, (bo, st) in zip(ARMS, PURCHASES):
                    hidden = [z for z, (bb, ss) in enumerate(LABELS)
                              if (not bo or bb == b) and (not st or ss == s)]
                    cond = probability[hidden].sum(0) * (c % 3 == j)
                    safe = np.array([z[cond > 0].min() >= -EPS for z in delta.transpose(1, 0, 2)])
                    pay = np.einsum('dhc,dc->h', v, cond) / cond.sum()
                    pay[~safe] = -np.inf
                    pay[blind[j]] += EPS
                    branch = pay.argmax()
                    mat[name][y, j] = branch
                    gross[name][y, j] = (v[:, branch] * actual).sum() / actual.sum()
        original = menu((mat, mass, gross), PRICE, PRICE)
        for name in REPORTS:
            a, m, _, _ = original[name]
            np.testing.assert_array_equal(policy[name].buy[span], m.transpose(1, 0, 2))
            np.testing.assert_array_equal(policy[name].branch[span], a.T)
            for part, keys in (('cal', CAL), ('test', TEST)):
                expected = evaluate(policy[name], grids[part], q)
                obs = [score(original[name], result[key], key[0], q[int(key[0] >= .1)],
                             PRICE, PRICE, original['neither']) for key in keys]
                fields = [k for k in expected if k != 'service_floor']
                np.testing.assert_allclose([expected[k][span].mean() for k in fields],
                                           [np.mean([r[k] for r in obs]) for k in fields],
                                           atol=1e-11, rtol=0)


def directions(buy, grids, traces, reference):
    rows = []
    for k_low in (3, 4, 5):
        k_high = 8-k_low
        spec, sens = q = ((k_low+.5)/6, (k_high+.5)/6)
        mass = label_law(q)[1]
        assert np.isclose((spec+sens)/2, .75)
        recalibrated = buy(q)
        independent_asymmetry(reference, grids, q, recalibrated)
        record_plans(f'correct_low{k_low}_high{k_high}', recalibrated, traces)
        # Worked example: first seed, cheapest quote, zero persistence.
        assert ROWS[0] == (21, .045, 0)
        chosen = recalibrated['adaptive']
        expected_plans = {3: [3, 3, 3, 3], 4: [3, 2, 3, 3], 5: [3, 2, 3, 3]}
        np.testing.assert_array_equal(chosen.branch[0], expected_plans[k_low])
        assert chosen.first[0] == {3: 0, 4: 4, 5: 5}[k_low]
        volume = mass @ chosen.buy[0].sum(-1)
        assert abs(volume - {3: 0, 4: 1.5, 5: 4/3}[k_low]) < 1e-12
        for sample, grid in grids.items():
            pooled = describe(buy(.75), grid, q)
            for mode, policy in [('separate', recalibrated), ('pooled', buy(.75)),
                                 ('plug80', buy(.8))]:
                data = describe(policy, grid, q)
                for (model, name), row in data.items():
                    diff = row['npv'] - pooled[model, name]['npv']
                    if sample == 'cal' and mode == 'separate':
                        assert diff >= -3*EPS
                    if k_low == 4 and mode == 'separate':
                        assert abs(diff) < 1e-12
                    rows.append(dict(correct_low=k_low, correct_high=k_high, specificity=spec,
                                     sensitivity=sens, balanced_accuracy=(sens+spec)/2,
                                     pr_high=mass[1]+mass[3], high_if_called_high=sens/(1-spec+sens),
                                     low_if_called_low=spec/(1-sens+spec), sample=sample,
                                     algorithm=model, mode=mode, rule=name, **row, vs_pooled=diff))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify', action='store_true', help='recompute in memory; compare to saved outputs')
    args = p.parse_args()
    assert not set(CAL).intersection(TEST)
    blind, safe, cal, test, reference = compile_market()
    buy = make_buyer(blind, safe, cal)
    grids = {'cal': cal, 'test': test}
    crosscheck(buy, (cal, test), reference)
    traces = []
    err = directions(buy, grids, traces, reference)
    print(err.query('algorithm=="PPO" and sample=="test" and mode=="separate" and rule=="adaptive"')[
        ['correct_low','correct_high','staff_buys','vs_neither','vs_fixed','vs_pooled']].to_string(index=False),
        flush=True)
    values = comparison(buy, grids, traces)
    checks, paths = learning(buy, grids)
    print(checks.query('prior=="uniform" and n==10 and algorithm=="PPO" and rule=="adaptive"')[
        ['sample','additional','current_net','revised_net','gain','plan_change']].to_string(index=False),
        flush=True)
    tables = {'comparison': values, 'verification': checks, 'outcomes': paths,
              'direction': err, 'strategies': pd.DataFrame(traces)}
    if not args.verify:
        OUT.mkdir(exist_ok=True)
    for name, df in tables.items():
        path = OUT / (name+'.csv')
        assert not df.isna().any().any()
        if args.verify:
            pd.testing.assert_frame_equal(df, pd.read_csv(path, dtype={'seed': str}),
                                          check_dtype=False, rtol=1e-10, atol=1e-12)
        else:
            df.to_csv(path, index=False, float_format='%.14g')
        print('Verified' if args.verify else 'Wrote', path, len(df))


if __name__ == '__main__':
    main()
