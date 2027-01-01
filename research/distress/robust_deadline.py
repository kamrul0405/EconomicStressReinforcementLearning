"""Calibrate a deadline-robust choice between two frozen order schedules.

Usage: python robust_deadline.py [--verify] from research/distress.
See robust_deadline_protocol.md. Report arrival maps and PPO library unchanged.
"""
import argparse
from itertools import product

import numpy as np
import pandas as pd

from staff_value import D, CAL, TEST, OLD, NEW, N, QUOTES, branches, models, values
from risk_timing import frozen, FEE

OUT = D / 'robust_deadline'
RATES = ((.85, .95), (.90, .90), (.95, .85))
SEEDS = OLD + NEW
POLICIES = ('staged', 'parallel', 'robust', 'neither', 'uniform', 'common')


def evaluate(payoff, choices, cases):
    """Exact expected outcomes conditional on a seed, quote and persistence."""
    contexts = np.arange(N)
    cash, work, load = [np.array([v[k] for v in payoff]) for k in range(3)]
    high = (np.array([d for d, _ in cases]) >= .1).astype(int)
    prob = np.where(high[:, None] == np.arange(2), .8, .2)[:, None, :]
    blind = choices['neither']
    pair = choices['both']
    fallback = np.where(choices['buy_S'], choices['occupancy'], pair)
    fee_stage = (choices['buy_B'] + choices['buy_S']) * FEE
    fee_parallel = choices['parallel'] * 2 * FEE
    assert np.all(choices['adaptive'] == pair)

    def read(v, u):
        return v[:, u, contexts[:, None]]

    def avg(x):
        # Four occupancy profiles remain equally weighted, persistence known.
        return x.reshape(len(cases), 4, 3, 2).sum(axis=(1, 3)) / 4

    staged, parallel, neither = [], [], []
    for low, h in RATES:
        p = np.asarray([low, h])[high, None, None]

        def stage(v):
            return avg(prob * (p * read(v, pair) + (1 - p) * read(v, fallback)))

        def matched(u, v):
            return avg(prob * read(v, u))

        staged.append(np.stack([stage(cash) - avg(prob * fee_stage),
                                stage(work), avg(prob * fee_stage)]))
        parallel.append(np.stack([matched(pair, cash) - avg(prob * fee_parallel),
                                   matched(pair, work), avg(prob * fee_parallel)]))
        neither.append(np.stack([matched(blind, cash), matched(blind, work),
                                  np.zeros_like(load[:, :3])]))
    ret = {k: np.array(a) for k, a in [('staged', staged),
                                      ('parallel', parallel), ('neither', neither)]}
    # An entirely unpurchased cell cannot gain or lose via report timing,
    # including when the original report labels would change.
    return ret, load.reshape(len(cases), 4, 3).mean(axis=1)


def gates(rules):
    rules['uniform'] = ((rules.eligible == 1) & (rules.cal_90_90 > 1e-9)).astype(int)
    rules['common'] = 0
    for _, u in rules.groupby('seed'):
        z = u[u.eligible == 1]
        values = z[['cal_85_95', 'cal_90_90', 'cal_95_85']].to_numpy()
        masks = np.array(list(product((False, True), repeat=len(z))))
        gains = masks @ values / 9
        floor = gains.min(axis=1)
        options = np.flatnonzero(floor >= floor.max() - 1e-9)
        best = min(options, key=lambda n: np.sum(masks[n]))
        assert floor[best] > -1e-9
        rules.loc[z.index, 'common'] = masks[best].astype(int)
    assert rules.eval('uniform <= eligible and common <= eligible').all()
    return rules


def experiment():
    grid = models()
    table = frozen()
    cells, outcomes = [], []
    core = POLICIES[:4]
    for i, j in product(range(len(SEEDS)), range(len(QUOTES))):
        seed, quote = SEEDS[i], QUOTES[j]
        flow = branches(seed, quote)
        choices = {key: val[i, j] for key, val in table.items()}
        eligible = choices['parallel'][:3, 0].astype(bool)
        assert np.all(choices['parallel'][:, 0] == np.tile(eligible, 4))

        def outcomes_for(cases):
            v = [values(grid[quote][key], flow) for key in cases]
            return evaluate(v, choices, cases)

        cal, cal_load = outcomes_for(CAL)
        delta = (cal['staged'][:, 0] - cal['parallel'][:, 0]).mean(axis=1)
        floor = delta.min(axis=0)
        stage = eligible & (floor > 1e-9)
        np.testing.assert_array_equal(stage, (eligible & (delta > 1e-9).all(axis=0)))
        np.testing.assert_allclose(delta[:, ~eligible], 0, atol=1e-12)

        test, test_load = outcomes_for(TEST)
        # Do not let the classification or late-report odds select a schedule.
        for r in range(3):
            cells.append(dict(seed=seed, build=quote, rho_index=r,
                              eligible=int(eligible[r]), stage=int(stage[r]),
                              cal_85_95=delta[0, r], cal_90_90=delta[1, r],
                              cal_95_85=delta[2, r], cal_worst=floor[r]))
        for part, cases, met, load in [('cal', CAL, cal, cal_load),
                                      ('test', TEST, test, test_load)]:
            met['robust'] = np.where(stage[None, None, None, :],
                                     met['staged'], met['parallel'])
            if part == 'cal':
                lower = (met['robust'][:, 0] - met['parallel'][:, 0]).mean(axis=1)
                assert np.min(lower) >= -1e-10
            for k, (low, high) in enumerate(RATES):
                for p in core:
                    score = met[p][k]
                    d = score - met['parallel'][k]
                    d_neither = score - met['neither'][k]
                    for a, (dep, extra) in enumerate(cases):
                        for r in range(3):
                            outcomes.append(dict(seed=seed, build=quote, rho_index=r,
                                                 timely_low=low, timely_high=high,
                                                 sample=part, deploy=dep, extra=extra,
                                                 policy=p, npv=score[0, a, r],
                                                 vs_parallel=d[0, a, r],
                                                 vs_neither=d_neither[0, a, r],
                                                 service=score[1, a, r],
                                                 load=load[a, r], fee=score[2, a, r]))
    df = pd.DataFrame(outcomes)
    rule = gates(pd.DataFrame(cells))
    # Append two exploratory schedule-only gates, based on the already
    # fixed rules and the same paired payoffs, not on new policy fits.
    options = df[df.policy.isin(['staged', 'parallel'])].merge(
        rule[['seed', 'build', 'rho_index', 'uniform', 'common']],
        on=['seed', 'build', 'rho_index'], validate='many_to_one')
    for name in ('uniform', 'common'):
        gate = options[name].astype(bool)
        matched = options.loc[(options.policy == 'staged') == gate, df.columns].copy()
        matched['policy'] = name
        df = pd.concat([df, matched], ignore_index=True)
    b = df.groupby(['sample', 'timely_low', 'timely_high', 'policy'], as_index=False).agg(
        mean_npv=('npv', 'mean'), vs_parallel=('vs_parallel', 'mean'),
        vs_neither=('vs_neither', 'mean'), fee=('fee', 'mean'),
        service=('service', 'sum'), load=('load', 'sum'))
    b['service'] /= b.pop('load')
    # Distribution of economic settings, averaging across seeds and persistence.
    setting = df.groupby(['sample', 'timely_low', 'timely_high', 'policy',
                          'build', 'deploy', 'extra'], as_index=False)[
                              ['vs_parallel', 'vs_neither']].mean()
    # For each allocation, count how many settings retain a positive advantage.
    hits = setting.groupby(['sample', 'timely_low', 'timely_high', 'policy'])[
        'vs_parallel'].agg([lambda x: int((x > 1e-9).sum()),
                            lambda x: int((x < -1e-9).sum()), 'min', 'max'])
    hits.columns = ['settings_win', 'settings_loss', 'worst_setting', 'best_setting']
    b = b.merge(hits.reset_index(), validate='one_to_one')
    b['worst_allocation'] = b.groupby(['sample', 'policy']).vs_parallel.transform('min')

    # Verify both prior and missed-report accounting exactly against the
    # independent risk_timing.py path-wise calculation.
    risk = pd.read_csv(D / 'risk_timing/summary.csv')
    n = risk.query('quality=="nominal" and comparator=="neither"')
    m = risk.query('quality=="nominal" and comparator=="matched"')
    for ref, col in [(n, 'vs_neither'), (m, 'vs_parallel')]:
        z = b.query('sample=="test" and policy=="staged"').merge(
            ref, on=['timely_low', 'timely_high'], validate='one_to_one')
        assert len(z) == 3
        np.testing.assert_allclose(z[col], z.mean_gain, atol=1e-10, rtol=0)
    assert len(rule) == 90 and rule.eligible.sum() == 72
    assert rule.eval('stage <= eligible').all()
    assert len(df) == 3 * len(POLICIES) * len(SEEDS) * len(QUOTES) * (len(TEST) + len(CAL)) * 3
    # Store compact per-setting results, not 17,280 underlying rows.
    return {'rules': rule, 'summary': b, 'settings': setting}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    data = experiment()
    if not args.verify:
        OUT.mkdir(exist_ok=True, parents=True)
    for name, a in data.items():
        path = OUT / (name + '.csv')
        if args.verify:
            pd.testing.assert_frame_equal(a, pd.read_csv(path), check_dtype=False,
                                          atol=1e-10, rtol=1e-9)
        else:
            a.to_csv(path, index=False, float_format='%.13g')
    print('Verified' if args.verify else 'Wrote', len(data), 'tables.')
    print(data['rules'].groupby(['build', 'rho_index'])[
        ['eligible', 'stage', 'uniform', 'common']].sum())
    print(data['summary'].query('sample=="test"').to_string(index=False))


if __name__ == '__main__':
    main()

