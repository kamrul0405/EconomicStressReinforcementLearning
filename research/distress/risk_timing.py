"""Paired realised returns from frozen report rules: exact paths and Monte Carlo.

Run in research/distress. See risk_timing_protocol.md for design choices.
"""
import argparse
from itertools import product

import numpy as np
import pandas as pd

from audit_information import D, P, H, g, nextk, setup
from risk_timing_response import analyse_response
from staff_value import OLD, NEW, N, QUOTES, TEST, load_arm

OUT = D / 'risk_timing'
SEEDS = OLD + NEW
FEE, EPS = .00025, 1e-11
SAMPLES, RNG_SEED = 500_000, 31012027
QUALITY = {'nominal': .8, 'beta_9_3': .75}
DELIVERY = [(1., 1.), (.90, .90), (.85, .95), (.95, .85),
            (.80, 1.), (1., .80), (.80, .80), (0., 0.)]
BUYERS = ('matched', 'both', 'neither')
BITS = (0, 1)
assert [d >= .1 for d, _ in TEST] == [False] * 6 + [True] * 6
assert H == 6 and N == 12


def frozen():
    """Precompute the parallel start decision before revealing either label."""
    df = pd.read_csv(D / 'sequential_reports/rules.csv', dtype={'seed': str})
    df = df[(df.seed != 'DP') & (df.fee_B == FEE) & (df.fee_S == FEE)]
    keys = ['seed', 'build', 'rho', 'label_B', 'label_S']
    choices = df.pivot(index=keys, columns='rule', values='branch')
    adaptive = df[df.rule == 'adaptive'].set_index(keys)
    tab = choices.join(adaptive[['first', 'buy_B', 'buy_S']])
    tab['parallel'] = (tab.both != tab.neither).groupby(level=keys[:3]).transform('any')
    # Explicit order: seed x quote x 12 contexts x possible staff label.
    index = [(str(s), b, c % 3, (c // 3) % 2, z)
             for s, b, c, z in product(SEEDS, QUOTES, range(N), BITS)]
    a = tab.loc[index]
    assert set(a['first']) == {'neither', 'start_B'}
    assert (a.adaptive == a.both).all() and (a.parallel == a.buy_B).all()
    assert (a.loc[a.buy_S == 0, 'adaptive'] == a.loc[a.buy_S == 0, 'occupancy']).all()
    assert (a.buy_S <= a.buy_B).all()
    assert (a.buy_B.mean(), a.buy_S.mean()) == (.8, .4)
    shape = (len(SEEDS), len(QUOTES), N, 2)
    data = {k: a[k].to_numpy(dtype=int).reshape(shape)
            for k in ('adaptive', 'neither', 'occupancy', 'both', 'buy_B', 'buy_S', 'parallel')}
    for field in ('neither', 'occupancy', 'buy_B', 'buy_S', 'parallel'):
        np.testing.assert_array_equal(data[field][..., 0], data[field][..., 1])
    # Validate the label-blind decision to start in each of the 90 initial cells.
    for field in ('neither', 'buy_B', 'parallel'):
        assert tab.groupby(level=keys[:3])[field].nunique().max() == 1
    return data


def inputs():
    # Branch 0: original delayed PPO; 1..5 and 6..10: override the first
    # action then follow delayed PPO or the B-trained PPO, respectively.
    controllers = np.array([[load_arm(a, s).argmax(-1) for a in ('late', 'B')]
                            for s in SEEDS], dtype=np.int8)
    env = [[setup('US', d, e, b) for d, e in TEST] for b in QUOTES]
    cash, work, charge, load = (np.array([[v[k] for v in menu] for menu in env])
                                for k in (0, 1, 4, 5))
    return controllers, cash, work, charge, load


def exact_replay(rules, data):
    """Integrate the full joint distribution, retaining conditional moments.

    Condition on low/high true staffing, staff label and report timing.
    Subsequent changes of label accuracy and delivery need only reweight these
    strata. The two buyers always face the same realised demand sequence.
    """
    controllers, cash, work, charge, load = data
    paths = np.array(list(product(range(3), repeat=H))).T
    prev = np.vstack([np.full(paths.shape[1], 2), paths[:-1]])
    weights = P[:, prev, paths].prod(axis=1)
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-12, rtol=0)
    denom = len(SEEDS) * len(QUOTES) * N * 6  # six economics per staffing class
    names = ['mean', 'm2', 'win', 'loss', 'loss_sum', 'less_work',
             'loss_less_work', 'changed', 'work_delta']
    totals = np.zeros((2, 2, 2, len(BUYERS), len(names)))
    maxima = np.zeros(len(BUYERS))
    # Independent check against all 360 existing seed x stress-setting rows.
    ref = pd.read_csv(D / 'case_balance/cutoff.csv', dtype={'seed': str})
    ref = ref.set_index(['seed', 'build', 'deploy', 'extra'])
    for i, j in product(range(len(SEEDS)), range(len(QUOTES))):
        check = np.zeros((7, len(TEST)))
        for c in range(N):
            mass = weights[c % 3]

            def replay(branch):
                # Each policy sees demand only at the start of the year.
                k, r = 0, 2
                value = np.zeros((len(TEST), paths.shape[1]))
                served = np.zeros_like(value)
                arm = controllers[i, int(branch >= 6)]
                for t, rn in enumerate(paths):
                    u = (branch - 1) % 5 if t == 0 and branch else arm[t, c, k, r]
                    action_cost = charge[j][:, u]
                    if action_cost.ndim == 1:
                        action_cost = action_cost[:, None]
                    value += g**t * (g * cash[j][:, c // 3, k, u, rn] - action_cost)
                    served += g**(t+1) * work[j][:, c // 3, k, u, rn]
                    k, r = nextk[k, u], rn
                    assert np.min(k) >= 0
                return value, served

            local = {key: a[i, j, c] for key, a in rules.items()}
            plan = {u: replay(u) for u in np.unique(np.concatenate(
                [local[k] for k in ('adaptive', 'occupancy', 'neither')]))}
            need = sum(g**(t+1) * load[j][:, rn] for t, rn in enumerate(paths))
            check[-1] += need @ mass / N
            for z in BITS:
                q, blind = local['adaptive'][z], local['neither'][z]
                start, second = local['buy_B'][z], local['buy_S'][z]
                late_q = local['occupancy'][z] if second else q
                pair_q = local['both'][z] if local['parallel'][z] else blind
                assert q == pair_q
                fee = (start + second) * FEE
                # Reconcile expected levels, not just differences, with the
                # existing marginal replay (80% symmetric accuracy).
                pz = np.repeat([.8 if z == h else .2 for h in BITS], 6)
                check += np.stack([plan[q][0] @ mass - fee, plan[late_q][0] @ mass - fee,
                                   plan[q][0] @ mass - 2 * FEE, plan[blind][0] @ mass,
                                   plan[q][1] @ mass, plan[late_q][1] @ mass,
                                   np.zeros(len(TEST))]) * pz / N
                comparators = [(pair_q, 2 * local['parallel'][z]),
                               (local['both'][z], 2), (blind, 0)]
                for late, current in enumerate((q, late_q)):
                    for m, (other, n_reports) in enumerate(comparators):
                        v = plan[current][0] - plan[other][0] + n_reports * FEE - fee
                        w = plan[current][1] - plan[other][1]
                        v[np.abs(v) < EPS] = 0.
                        short, loss = w < -EPS, v < 0.
                        maxima[m] = max(maxima[m], np.max(np.abs(v)))
                        stats = np.stack([v, v*v, v > 0., loss, np.maximum(-v, 0),
                                          short, short & loss, np.full_like(v, current != other), w])
                        totals[:, z, late, m] += ((stats @ mass).reshape(len(names), 2, 6)
                                                 .sum(axis=-1).T / denom)
        expected = ref.loc[[(str(SEEDS[i]), QUOTES[j], d, e) for d, e in TEST],
                           ['adaptive', 'miss', 'both', 'neither',
                            'on_time_service', 'late_service']].to_numpy()
        check[4:6] /= check[6]
        np.testing.assert_allclose(check[:6].T, expected, atol=1e-10, rtol=0)
    return totals, maxima


def mix(totals, q, rates):
    """One-decision predictive law; the label error is independent given class."""
    probs = np.zeros((2, 2, 2))
    for h, z in product(BITS, repeat=2):
        probs[h, z] = .5 * (q if h == z else 1-q) * np.array([rates[h], 1-rates[h]])
    np.testing.assert_allclose(probs.sum(), 1., rtol=0, atol=1e-12)
    return np.einsum('hzl,hzlmk->mk', probs, totals)

def paths_for_plot(stage, parallel, switch):
    """Keep indexed draws and un-smoothed pointwise bands, not fitted curves."""
    samples, bands = [], []
    for group, mask in (('all', np.ones(SAMPLES, bool)), ('changed', switch)):
        idx = np.flatnonzero(mask)
        assert len(idx) >= 64
        coalesced = {}
        for row in idx[:64]:
            key = tuple(np.round(np.r_[stage[row], parallel[row]], 12))
            coalesced.setdefault(key, []).append(int(row))
        for rows in coalesced.values():
            row = rows[0]
            for t, (x, y) in enumerate(zip(stage[row], parallel[row])):
                samples.append(dict(group=group, draw_id=row + 1, multiplicity=len(rows),
                                    year=t, staged=x, matched=y, difference=x-y))
        for t in range(H + 1):
            x, y = stage[idx, t], parallel[idx, t]
            for metric, obs in [('staged', x), ('matched', y), ('difference', x-y)]:
                lo, mid, hi = np.quantile(obs, [.05, .5, .95], method='inverted_cdf')
                bands.append(dict(group=group, n=len(idx), year=t, metric=metric,
                                  p05=lo, p50=mid, p95=hi, mean=obs.mean()))
    return {'paths': pd.DataFrame(samples), 'bands': pd.DataFrame(bands)}


def monte_carlo(rules, data):
    """Directly draw next loads; do not sample from the exact outcome table."""
    controllers, cash, work, charge, _ = data
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))
    i, j, e, c = [rng.integers(n, size=SAMPLES) for n in (len(SEEDS), len(QUOTES), len(TEST), N)]
    truth = (e >= 6).astype(int)
    quality_draw = rng.random(SAMPLES)
    match = {'nominal': quality_draw < .8,
             'beta_9_3': quality_draw < rng.beta(9., 3., size=SAMPLES)}
    deadline = rng.random(SAMPLES)
    previous = np.full(SAMPLES, 2)
    arrivals = []
    for _ in range(H):
        cdf = np.cumsum(P[c % 3, previous], axis=1)
        u = rng.random(SAMPLES)
        previous = (u >= cdf[:, 0]).astype(int) + (u >= cdf[:, 1])
        arrivals.append(previous)

    def sampled_replay(branch):
        cumulative = np.zeros((SAMPLES, H + 1))
        work_covered = np.zeros(SAMPLES)
        k, r = np.zeros(SAMPLES, int), np.full(SAMPLES, 2)
        for t, rn in enumerate(arrivals):
            u = controllers[i, (branch >= 6).astype(int), t, c, k, r]
            if t == 0:
                u = np.where(branch > 0, (branch - 1) % 5, u)
            idx = (j, e, c // 3, k, u, rn)
            cumulative[:, t+1] = (cumulative[:, t] - g**t * charge[j, e, u]
                                  + g**(t+1) * cash[idx])
            work_covered += g**(t+1) * work[idx]
            k, r = nextk[k, u], rn
            assert np.min(k) >= 0
        return cumulative, work_covered

    a = {key: val[i, j, c] for key, val in rules.items()}
    start, second = a['buy_B'][:, 0], a['buy_S'][:, 0]
    fee = FEE * (start + second)
    neither, baseline_work = sampled_replay(a['neither'][:, 0])
    fallback, late_work = sampled_replay(a['occupancy'][:, 0])
    observations = {}
    graphs = {}
    for quality, correct in match.items():
        z = np.where(correct, truth, 1 - truth)
        row = (np.arange(SAMPLES), z)
        full_branch = a['both'][row]
        gross, both_work = sampled_replay(full_branch)
        gate = a['parallel'][:, 0].astype(bool)
        matched = np.where(gate, gross[:, -1] - 2*FEE, neither[:, -1])
        assert np.all(gate | (full_branch == a['neither'][:, 0]))
        alternatives = [(matched, both_work), (gross[:, -1] - 2*FEE, both_work),
                        (neither[:, -1], baseline_work)]
        for rates in DELIVERY:
            late = (second == 1) & (deadline >= np.asarray(rates)[truth])
            switch = late & (full_branch != a['occupancy'][:, 0])
            net = np.where(late, fallback[:, -1], gross[:, -1]) - fee
            served = np.where(late, late_work, both_work)
            if quality == 'nominal' and rates == (.9, .9):
                stage_path = np.where(late[:, None], fallback, gross) - fee[:, None]
                parallel_path = np.where(gate[:, None], gross - 2 * FEE, neither)
                graphs = paths_for_plot(stage_path, parallel_path, switch)
            for m, (other, other_work) in enumerate(alternatives):
                delta = net - other
                observations[quality, rates, m] = (delta.mean(), (delta < -EPS).mean(),
                                                    (served < other_work - EPS).mean())
    return observations, graphs


def error_bound(var, centred_bound, log_factor):
    """Two-sided Bernstein bound, with a union bound over all tested moments."""
    a = centred_bound * log_factor / (3 * SAMPLES)
    return a + np.sqrt(a*a + 2*var*log_factor/SAMPLES)


def run():
    rules, data = frozen(), inputs()
    totals, maxima = exact_replay(rules, data)
    observations, table = monte_carlo(rules, data)
    # Three diagnostics per row: mean return, frequency of financial loss,
    # frequency of covering less work. No independence across rows needed.
    log_factor = np.log(2 * 3 * len(observations) / .01)
    summary, checks = [], []
    for (quality, q), rates in product(QUALITY.items(), DELIVERY):
        exact = mix(totals, q, rates)
        for m, buyer in enumerate(BUYERS):
            key = dict(quality=quality, accuracy=q, timely_low=rates[0],
                       timely_high=rates[1], comparator=buyer)
            mu, m2, win, loss, negative, short, joint, change, work_delta = exact[m]
            tie = max(0., 1.-win-loss)
            assert abs(win + tie + loss - 1.) < EPS
            if m == 0:
                assert loss <= change + EPS and short <= change + EPS
            if m < 2 and min(rates) == 1.:
                assert abs(mu - (m + 1)*.0001) < EPS and loss == 0. and change == 0.
            summary.append(dict(**key, mean_gain=mu, win=win, tie=tie, loss=loss,
                                loss_if_losing=negative/loss if loss else np.nan,
                                loss_if_losing_in_fees=negative/loss/FEE if loss else np.nan,
                                less_work=short, loss_and_less_work=joint,
                                changed_branch=change, mean_work_change=work_delta))
            diagnostic = dict(**key, n=SAMPLES)
            estimated = observations[quality, rates, m]
            for name, emp, true, var, limit in [
                ('gain', estimated[0], mu, max(m2-mu*mu, 0.), maxima[m] + abs(mu)),
                ('loss', estimated[1], loss, loss * (1-loss), 1.),
                ('less_work', estimated[2], short, short * (1-short), 1.)
            ]:
                bound = error_bound(var, limit, log_factor)
                error = abs(emp - true)
                assert error <= bound + EPS
                diagnostic.update({name + '_mc': emp, name + '_abs_error': error,
                                   name + '_se': np.sqrt(var/SAMPLES), name + '_bound99': bound})
            checks.append(diagnostic)
    table.update(summary=pd.DataFrame(summary), mc=pd.DataFrame(checks))
    symmetric_mean = [p for p in DELIVERY if np.isclose(np.mean(p), .9)]
    table['response'] = analyse_response(rules, table['summary'], FEE, symmetric_mean)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='check stored tables without rewriting')
    args = parser.parse_args()
    results = run()
    if not args.verify:
        OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        target = OUT / (name + '.csv')
        if args.verify:
            pd.testing.assert_frame_equal(frame, pd.read_csv(target), check_dtype=False,
                                          atol=1e-11, rtol=1e-9)
        else:
            frame.to_csv(target, index=False, float_format='%.13g')
    print('Verified' if args.verify else 'Wrote', len(results), 'tables;',
          SAMPLES, 'paired draws; 729 paths; 360 seed-setting rows reconciled.')
    print(results['summary'].query("quality=='nominal' and comparator=='matched'")[
        ['timely_low', 'timely_high', 'mean_gain', 'loss', 'loss_if_losing_in_fees',
         'less_work', 'changed_branch']].to_string(index=False))
    err = results['mc']
    print('Largest absolute Monte Carlo errors in mean gain and loss probability:',
          err.gain_abs_error.max(), err.loss_abs_error.max())


if __name__ == '__main__':
    main()

