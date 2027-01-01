"""Selective timing sensitivity: a missed deadline can itself be informative."""

from itertools import product

import numpy as np
import pandas as pd

from staff_value import CAL, TEST, OLD, NEW, N, QUOTES, branches, models, select, values


def response_map(cal, blind, original, assumed):
    """Choose actions on calibration economics only; leave all orders unchanged."""
    cash, work = [np.stack([v[k] for v in cal]) for k in (0, 1)]
    contexts = np.arange(N)
    cash -= cash[:, blind, contexts][:, None, :]
    work -= work[:, blind, contexts][:, None, :]
    late = original['occupancy'][:, 0].copy()
    early = original['both'].copy()
    for r, b in product(range(3), range(2)):
        use = (contexts % 3 == r) & ((contexts // 3) % 2 == b)
        payoff = cash[:, :, use].mean(axis=2)
        safe = work[:, :, use].min(axis=(0, 2)) >= -1e-9
        fallback = blind[r]
        assert safe[fallback]

        def choose(weights):
            # Keep the stricter original safety constraint even if an assumed
            # probability is zero. Ties favour the original no-report response.
            w = np.array([weights[int(d >= .1)] for d, _ in CAL])
            score = w @ payoff / w.sum()
            score[~safe] = -np.inf
            score[fallback] = 1e-9
            return np.argmax(score)

        # If no extra timing information is used, recover the old rule.
        assert np.all(late[use] == choose([1., 1.]))
        availability = np.array(assumed)
        late[use] = choose(1 - availability)
        for z in (0, 1):
            label = np.where(np.arange(2) == z, .8, .2)
            assert np.all(early[use, z] == choose(label))
            early[use, z] = choose(availability * label)
    return late, early


def laws(cases, truth):
    high = (np.array([d for d, _ in cases]) >= .1).astype(int)
    timely = np.asarray(truth)[high]
    staff = np.where(high[:, None] == np.arange(2), .8, .2)
    return staff[:, None, :, None] * np.stack([timely, 1 - timely], axis=1)[:, None, None, :]


def analyse_response(rules, primary, fee, delivery):
    """Join exact expected outcomes over staff labels and timing states."""
    grid = models()
    rows = []
    for i, j in product(range(len(OLD + NEW)), range(len(QUOTES))):
        seed, quote = (OLD + NEW)[i], QUOTES[j]
        flow = branches(seed, quote)
        cal = [values(grid[quote][key], flow) for key in CAL]
        test = [values(grid[quote][key], flow) for key in TEST]
        entry = {key: val[i, j] for key, val in rules.items()}
        blind = select(cal, False, None)[0][0, np.arange(N) % 3]
        assert np.all(blind == entry['neither'][:, 0])
        second = entry['buy_S'].astype(bool)
        charge = fee * (entry['buy_B'][:, 0] + entry['buy_S'][:, 0]).mean()
        parallel_charge = fee * 2 * entry['parallel'][:, 0].mean()
        parallel = entry['both']
        no = entry['neither'][:, :, None]
        ontime = entry['adaptive']
        missed = np.where(second, entry['occupancy'], ontime)
        frozen = np.stack([ontime, missed], axis=2)

        def indexed(v, choice):
            return v[:, choice, np.arange(N)[:, None, None]]

        previous = np.array([v[0] for v in cal])
        cash, work = [np.array([v[k] for v in test]) for k in (0, 1)]
        options = {r: response_map(cal, blind, entry, r) for r in delivery}
        for low, high in delivery:
            late, early = options[low, high]
            late_bad, early_bad = options[high, low]

            def policy(missed_update, timely_update):
                a = np.where(second, timely_update, ontime)
                b = np.where(second, missed_update[:, None], ontime)
                assert np.all(b[:, 0] == b[:, 1])  # no late label used
                return np.stack([a, b], axis=2)

            buyers = {'frozen': frozen,
                      'late_only': policy(late, ontime),
                      'arrival_and_late': policy(late, early),
                      'rates_reversed': policy(late_bad, early_bad)}
            p = laws(TEST, (low, high))
            p0 = laws(CAL, (low, high))
            for method, choice in buyers.items():
                if low == high:
                    np.testing.assert_array_equal(choice, frozen)
                if method != 'rates_reversed':
                    advantage = p0 * (indexed(previous, choice) - indexed(previous, frozen))
                    assert advantage.sum() / (N * len(CAL)) > -1e-9
                gain = indexed(cash, choice)
                loss = (indexed(work, choice) < indexed(work, no) - 1e-9) & (p > 0)

                def average(arr):
                    return (p * arr).sum(axis=(1, 2, 3)) / N

                vs_parallel = average(gain - indexed(cash, parallel[:, :, None])) - charge + parallel_charge
                vs_neither = average(gain - indexed(cash, no)) - charge
                changed = average(choice != frozen)
                rows.append(dict(timely_low=low, timely_high=high, method=method,
                                 vs_matched=vs_parallel.mean(), vs_neither=vs_neither.mean(),
                                 changed_probability=changed.mean(),
                                 service_breaches=loss.any(axis=(1, 2, 3)).sum()))
    out = pd.DataFrame(rows).groupby(['timely_low', 'timely_high', 'method'], as_index=False).agg(
        vs_matched=('vs_matched', 'mean'), vs_neither=('vs_neither', 'mean'),
        changed_probability=('changed_probability', 'mean'), service_breaches=('service_breaches', 'sum'))
    base = out[out.method == 'frozen']
    for comparator in ('matched', 'neither'):
        ref = primary[(primary.quality == 'nominal') & (primary.comparator == comparator)]
        q = base.merge(ref, on=['timely_low', 'timely_high'], validate='one_to_one')
        assert len(q) == len(delivery)
        np.testing.assert_allclose(q['vs_' + comparator], q.mean_gain, rtol=0., atol=1e-10)
    return out

