"""Historical test, not a forecast with point-in-time accounts. See PLAN.md."""
import argparse
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COLS = {
    'Provider CCN': 'ccn', 'State Code': 'state', 'CCN Facility Type': 'type',
    'Provider Type': 'pt', 'Fiscal Year Begin Date': 'begin', 'Fiscal Year End Date': 'end',
    'Number of Beds': 'beds', 'Total Bed Days Available': 'available',
    'Total Days (V + XVIII + XIX + Unknown)': 'days',
    'Total Discharges (V + XVIII + XIX + Unknown)': 'discharges',
    'Net Patient Revenue': 'rev', 'Net Income from Service to Patients': 'op',
    'Total Fixed Assets': 'assets', 'Total Current Assets': 'ca',
    'Total Current Liabilities': 'cl',
}


def load(raw, rates):
    files = json.loads((ROOT/'data/manifest.json').read_text())
    frames = []
    for record in files:
        if not record['file'].startswith('cost_'):
            continue
        path = raw / record['file']
        if sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'Not the locked CMS vintage: {path.name}')
        d = pd.read_csv(path, dtype={'Provider CCN': str}, usecols=list(COLS)).rename(columns=COLS)
        frames.append(d)
    assert len(frames) == 14
    p = pd.concat(frames, ignore_index=True)
    for col in ('begin', 'end'):
        p[col] = pd.to_datetime(p[col], errors='coerce')
    for col in ('pt', 'beds', 'available', 'days', 'discharges', 'rev', 'op', 'assets', 'ca', 'cl'):
        p[col] = pd.to_numeric(p[col], errors='coerce')
    p['year'] = p.end.dt.year
    p['length'] = (p.end - p.begin).dt.days + 1
    p['margin'] = p.op / p.rev
    p['occ'] = p.days / p.available
    p['ccn'] = p.ccn.str.zfill(6)
    p = p[p.type.isin(['STH', 'CAH']) & (p.pt == 1) & p.length.between(330, 400)
          & (p.beds > 0) & (p.available > 0) & (p.discharges > 0) & (p.rev > 1e6)
          & p.occ.between(0, 1.1) & p.margin.between(-1, 1)].copy()
    p['distance'] = abs(p.length - 365)
    p['vol'] = 365 * p.discharges / p.length
    p = p.sort_values(['ccn', 'year', 'distance', 'end'], ascending=[True, True, True, False])
    p = p.drop_duplicates(['ccn', 'year']).dropna(subset=['state', 'ccn'])
    key = ['ccn', 'state', 'type', 'year']
    prev = p[key + ['vol', 'end']].copy()
    prev['year'] += 1
    fut = p[key + ['vol', 'margin', 'assets', 'begin']].copy()
    fut['year'] -= 1
    a = p.merge(prev, on=key, suffixes=('', '_prev'), validate='1:1')
    a = a[(a.begin - a.end_prev == pd.Timedelta(days=1)) & (a.year <= 2023)].copy()
    r = pd.read_csv(rates, parse_dates=['cut', 'observation_date'])
    assert (r.observation_date <= r.cut).all() and r.cut.is_unique
    a = pd.merge_asof(a.sort_values('end'), r.sort_values('cut'), left_on='end',
                      right_on='cut', tolerance=pd.Timedelta(days=100), direction='backward')
    a = a.dropna(subset=['DGS3MO'])
    print('Baselines before checking current assets and liabilities:', len(a))
    a = a[(a.cl > 0) & (a.ca >= 0)].merge(fut, how='left', on=key, suffixes=('', '_next'),
                                           validate='1:1')
    a['missing'] = (a.begin_next - a.end != pd.Timedelta(days=1))
    a['thin'] = a.ca < a.cl
    a['grow'] = 100*a.vol > 105*a.vol_prev + 1e-8
    a['high'] = a.DGS3MO >= 3
    a['loss'] = (a.margin_next - a.margin < -0.01)
    a['deficit'] = (a.margin_next < 0)
    a['expansion'] = (a.assets_next > a.assets)
    assert (a.cut <= a.end).all() and not a.duplicated(['ccn', 'year']).any()
    return a


def fit(d, outcome, label, scores):
    """Saturated group cells plus covariates, CR1 by state for fixed dates."""
    h, g, v = (d[k].astype(float) for k in ('high', 'grow', 'thin'))
    x = pd.DataFrame(dict(intercept=1., thin=v, grow=g, high=h, vg=v*g, vh=v*h, gh=g*h, vgh=v*g*h,
                          margin=d.margin, square=d.margin**2, occ=d.occ, size=np.log(d.beds)))
    if label == 'margin_only':
        x = x.drop(columns=['occ', 'size'])
    if label == 'margin_spline':
        for knot in [-.2, -.1, -.05, 0., .05, .1, .2]:
            x[str(knot)] = (d.margin-knot).clip(lower=0)
    if label != 'margin_only':
        x = x.join(pd.get_dummies(d[['state', 'year', 'type']].astype(str), drop_first=True))
    # If the rate flag is collinear with calendar effects, drop only its main effect.
    if d.groupby('year').high.nunique().max() == 1:
        x = x.drop(columns='high')
    X = x.to_numpy(dtype=float)
    y = 100*d[outcome].to_numpy(float)
    n, k = X.shape
    b, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    assert rank == k
    score = pd.DataFrame(X*(y-X@b)[:, None]).groupby(d.state.to_numpy()).sum().to_numpy()
    clusters = len(score)
    A = np.linalg.solve(X.T @ X, score.T)
    A *= np.sqrt((clusters/(clusters-1)) * ((n-1)/(n-k)))
    cov = A @ A.T
    scores[label] = (b[x.columns.get_loc('vgh')], A[x.columns.get_loc('vgh')])
    out = []
    for effect, terms in [('triple', ['vgh']), ('grower_low', ['thin', 'vg']),
                          ('grower_high', ['thin', 'vg', 'vh', 'vgh']),
                          ('grower_shift', ['vh', 'vgh']), ('nongrower_shift', ['vh'])]:
        w = x.columns.isin(terms).astype(float)
        value = w @ b
        width = t.ppf(.975, clusters-1) * np.sqrt(w @ cov @ w)
        out.append(dict(test=label, outcome=outcome, effect=effect, n=n, providers=d.ccn.nunique(),
                        states=clusters, pp=value, low=value-width, high=value+width))
    return out


def diagnostics(d):
    """No threshold search. Fit historical frequencies on completed pre-2022 outcomes."""
    d = d.assign(negative=d.margin < 0)
    tr = d[d.year <= 2020]
    test = d[d.high].copy()
    assert tr.year.max()+1 < test.year.min()
    for name, keys in [('prior', ['negative']), ('both', ['negative', 'thin'])]:
        ref = tr.groupby(keys).deficit.mean().rename(name)
        test = test.join(ref, on=keys, validate='m:1')
        assert not test[name].isna().any()
    test['prior_error'] = (test.prior - test.deficit.astype(int))**2
    test['both_error'] = (test.both - test.deficit.astype(int))**2
    test['margin_miss'] = (test.negative != test.deficit)
    test['thin_miss'] = (test.thin != test.deficit)
    test['delta'] = test.both_error - test.prior_error
    results = []
    for name, frame in [('all', test), ('recent_growers', test[test.grow])]:
        for year, z in [('pooled', frame), *frame.groupby('year')]:
            # Paired state-cluster interval conditional on the original fitted cell risks.
            u = (z.delta - z.delta.mean()).groupby(z.state).sum()/len(z)
            width = t.ppf(.975, len(u)-1) * np.sqrt((u**2).sum()*len(u)/(len(u)-1))
            results.append(dict(group=name, year=str(year), train_n=len(tr), n=len(z),
                                margin_miss=z.margin_miss.mean(), thin_miss=z.thin_miss.mean(),
                                prior_brier=z.prior_error.mean(), both_brier=z.both_error.mean(),
                                delta=z.delta.mean(), lo=z.delta.mean()-width, hi=z.delta.mean()+width))
    by_sign = test[test.grow].groupby(['negative', 'thin']).agg(
        n=('ccn', 'size'), providers=('ccn', 'nunique'), deficit=('deficit', 'mean'))
    return pd.DataFrame(results), by_sign.reset_index()


def run(a):
    d = a[~a.missing].copy()
    groups = ['high', 'grow', 'thin']
    observed = d.groupby(groups).agg(n=('ccn', 'size'), providers=('ccn', 'nunique'),
                                      loss=('loss', 'mean'), deficit=('deficit', 'mean'))
    cells = a.groupby(groups).agg(eligible=('ccn', 'size'), missing=('missing', 'mean')).join(observed)
    assert len(cells) == 8 and cells.n.sum() == len(d)
    both = d.groupby('ccn').high.transform('nunique') == 2
    rows, scores = [], {}
    for label, frame, target in [
        ('primary', d, 'loss'),
        ('exclude_2020_22', d[~(d.year+1).between(2020, 2022)], 'loss'),
        ('both_windows', d[both], 'loss'),
        ('short_term', d[d.type == 'STH'], 'loss'),
        ('any_growth', d.assign(grow=d.vol > d.vol_prev + 1e-10), 'loss'),
        ('rate_4', d.assign(high=d.DGS3MO >= 4), 'loss'),
        ('deficit', d, 'deficit'),
        ('margin_only', d, 'deficit'),
        ('margin_spline', d, 'deficit'),
        ('future_growth', d.assign(grow=100*d.vol_next > 105*d.vol + 1e-8), 'loss'),
        ('missing_followup', a, 'missing'),
        ('asset_growth', d[(d.assets > 0) & (d.assets_next > 0)], 'expansion'),
    ]:
        rows.extend(fit(frame, target, label, scores))
    main, original = scores['primary']
    alt, future = scores['future_growth']
    width = t.ppf(.975, len(original)-1) * np.linalg.norm(future-original)
    rows.append(dict(test='future_minus_prior', outcome='loss', effect='triple',
                     n=len(d), providers=d.ccn.nunique(), states=len(original), pp=alt-main,
                     low=alt-main-width, high=alt-main+width))
    screen, persistence = diagnostics(d)
    annual = a.groupby(['year', 'high']).agg(baselines=('ccn', 'size'), missing=('missing', 'sum'))
    return {'cells': cells.reset_index(), 'contrasts': pd.DataFrame(rows),
            'coverage': annual.reset_index(), 'screen': screen, 'persistence': persistence}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=ROOT/'data')
    parser.add_argument('--rates', type=Path, default=ROOT/'results/market_challenge/rates.csv')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    for name, result in run(load(args.raw, args.rates)).items():
        dest = HERE / (name + '.csv')
        if name == 'coverage':
            result['year'] = result.year.astype('int64')
        if args.verify:
            pd.testing.assert_frame_equal(result, pd.read_csv(dest), atol=1e-7, rtol=1e-9)
        else:
            result.to_csv(dest, index=False, float_format='%.9f')
        print(name, 'verified' if args.verify else 'written', len(result))
