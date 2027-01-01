"""Does an earlier operator's reported labour pressure predict the next disclosure?
Offline replay from frozen SEC filing facts and Item 2.02/periodic report metadata.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / 'results'
OUT = ROOT / 'analyst_test'
SRC = ROOT / 'filing_forecast'
COMPANIES = ('HCA','THC','UHS','CYH','ARDT')
ENDPOINTS = ('labour', 'pretax')


def read():
    a = pd.read_csv(SRC / 'filing_audit.csv')
    e = pd.read_csv(OUT / 'event_dates.csv')
    a = a[a.field.isin(['rev','labor','pretax']) & (a.period >= '2022Q1')].copy()
    assert a.accession.isin(e.loc[e.form.isin(['10-Q','10-K']), 'accessionNumber']).all()
    x = a.merge(e, left_on=['ticker','accession'], right_on=['ticker','accessionNumber'],
                validate='many_to_one')
    assert (x.filingDate == x.filed).all() and (x.end == x.reportDate).all()
    x['usable'] = x[['filingDate']].assign(
        accepted=pd.to_datetime(x.acceptanceDateTime,utc=True).dt.tz_convert('America/New_York').dt.strftime('%Y-%m-%d')
    ).max(axis=1)
    g = x.assign(fact=x.sign*x.value).groupby(['ticker','period'])
    p = x.assign(fact=x.sign*x.value).pivot_table(index=['ticker','period'], columns='field',
                                                   values='fact', aggfunc='sum')
    p['ready'] = g.usable.max()
    p['source'] = ''
    for key, block in x.groupby(['ticker','period']):
        current = block.loc[block.sign == 1, 'url_y'].unique()
        assert len(current) == 1
        p.loc[key,'source'] = current[0]
    reference = pd.read_csv(SRC / 'quarterly_panel.csv').set_index(['ticker','period'])
    for col in ['labor','pretax','rev']:
        np.testing.assert_allclose(p[col], reference.loc[p.index,col], equal_nan=True)
    assert (p.rev.dropna()>0).all()
    p['labour'] = 100*p.labor/p.rev
    p['pretax'] = 100*p.pretax/p.rev
    return p, e[e.form=='8-K'].copy()


def assemble(p, events):
    rows = []
    for q in pd.period_range('2023Q1','2026Q3',freq='Q'):
        end = str(q.end_time.date())
        for t in COMPANIES:
            record = dict(ticker=t,quarter=str(q))
            rows.append(record)
            keys = [(t,str(w)) for w in (q,q-1,q-4)]
            if not all(key in p.index for key in keys):
                record['status'] = 'missing history'
                continue
            now, prev, annual = [p.loc[key] for key in keys]
            ev = events[(events.ticker==t) & (events.reportDate > end) &
                        (events.reportDate <= str((q+1).end_time.date()))].sort_values('reportDate')
            if ev.empty:
                record['status'] = 'no event'
                continue
            first = ev.iloc[0]
            cutoff = min(first.reportDate, first.filingDate, now.ready)
            assert max(prev.ready,annual.ready)<cutoff
            record.update(cutoff=cutoff,periodic=now.ready,first_8k=first.url,source=now.source,
                          history_asof=max(prev.ready,annual.ready))
            for k in ENDPOINTS:
                record[k] = now[k]
                record[k+'_base'] = (prev[k]+annual[k])/2
            record['status'] = ('eligible' if np.isfinite(record['labour']+record['labour_base'])
                                else 'missing labour or revenue')
    d = pd.DataFrame(rows)
    d['surprise'] = d.labour - d.labour_base
    assert not d.duplicated(['quarter','ticker']).any()
    return d


def predict(d, delay=1, drop=None, diagnostic=False):
    """No signal fallback is own-history. Delay 2 uses weekdays, not exchange sessions."""
    data = d[(d.status=='eligible') & (d.ticker != drop)].copy()
    lines = []
    for target in data.itertuples():
        peers = data[(data.quarter==target.quarter) & (data.ticker != target.ticker)]
        if not diagnostic:
            peers = peers[peers.periodic < target.cutoff]
            if delay > 1:
                peers = peers[peers.periodic.map(lambda y:np.busday_count(y,target.cutoff))>=delay]
            assert (peers.periodic < target.cutoff).all()
        assert (peers.ticker != target.ticker).all()
        move = .5 * peers.surprise.median() if len(peers) else 0.
        for k, sign in zip(ENDPOINTS,[1,-1]):
            actual = getattr(target,k)
            own = getattr(target,k+'_base')
            if not np.isfinite(actual+own):
                continue
            new = own + sign*move
            lines.append(dict(ticker=target.ticker,quarter=target.quarter,endpoint=k,
                              cutoff=target.cutoff,n_peers=len(peers),peers='|'.join(peers.ticker),
                              last_peer=max(peers.periodic,default=''),own=own,adjusted=new,actual=actual,
                              own_error=abs(actual-own),adjusted_error=abs(actual-new),
                              delta=abs(actual-new)-abs(actual-own)))
    return pd.DataFrame(lines)


def scores(group, name):
    rows = []
    for k,v in group.groupby('endpoint'):
        z = v.groupby('quarter').delta.agg(['sum','size'])
        n = len(z)
        rng = np.random.default_rng(2601)
        ids = rng.integers(n,size=(10000,n))
        vals = z['sum'].to_numpy()[ids].sum(axis=1)/z['size'].to_numpy()[ids].sum(axis=1)
        lo,hi = np.quantile(vals,[.025,.975])
        rows.append(dict(sample=name,endpoint=k,n=len(v),quarters=n,issuers=v.ticker.nunique(),
                         updates=int((v.n_peers>0).sum()),wins=int((v.delta<0).sum()),
                         errors_increased=int((v.delta>0).sum()),own_mae=v.own_error.mean(),
                         adjusted_mae=v.adjusted_error.mean(),delta=v.delta.mean(),lo=lo,hi=hi))
    return rows


def score_all(d):
    f = predict(d)
    ready = f[f.n_peers>0]
    z = scores(f,'fallback')+scores(ready,'available')
    slower = predict(d,delay=2)
    z += scores(slower[slower.n_peers>0],'two_weekdays')
    for t in COMPANIES:
        leave = predict(d,drop=t)
        z += scores(leave[leave.n_peers>0],'exclude_'+t)
    diagnostic = predict(d,diagnostic=True)
    for part, name in [(f,'all'),(ready,'available')]:
        key = ['quarter','ticker','endpoint']
        restricted = diagnostic.merge(part[key],on=key,validate='one_to_one')
        assert len(restricted)==len(part)
        z += scores(restricted,'infeasible_'+name)
    # Follow-up after seeing a large weight on CYH: separate the count of
    # reports from their identity. A hindsight diagnostic, not a signal.
    count_control = []
    for r in ready.itertuples():
        peers = d[(d.quarter==r.quarter) & (d.ticker!=r.ticker) & (d.status=='eligible')]
        sign = 1 if r.endpoint=='labour' else -1
        choices = list(combinations(peers.surprise, r.n_peers))
        errors = [abs(r.actual-r.own-sign*.5*np.median(selection)) for selection in choices]
        assert min(errors)-1e-10 <= r.adjusted_error <= max(errors)+1e-10
        count_control.append(dict(ticker=r.ticker,quarter=r.quarter,endpoint=r.endpoint,
                                  n_peers=r.n_peers,sets=len(errors),own_error=r.own_error,
                                  adjusted_error=np.mean(errors),delta=np.mean(errors)-r.own_error,
                                  timely_error=r.adjusted_error))
    control = pd.DataFrame(count_control)
    z += scores(control,'infeasible_equal_count')
    comparison = control.copy()
    comparison['own_error'] = control.adjusted_error
    comparison['adjusted_error'] = control.timely_error
    comparison['delta'] = comparison.adjusted_error-comparison.own_error
    comparison.loc[comparison.sets==1,'delta']=0.
    z += scores(comparison,'timely_minus_equal_count')
    return f,diagnostic,control,pd.DataFrame(z)


def verify_structure(d,f):
    for row in f.itertuples():
        known = d[(d.ticker!=row.ticker) & (d.quarter==row.quarter) & (d.periodic<row.cutoff)
                  & (d.status=='eligible')]
        assert set(known.ticker) == (set(row.peers.split('|')) if row.peers else set())
        if row.n_peers == 0:
            assert row.own==row.adjusted
        else:
            assert row.last_peer<row.cutoff
            sign = 1 if row.endpoint=='labour' else -1
            np.testing.assert_allclose(row.adjusted-row.own,sign*.5*np.median(known.labour-known.labour_base))
    # First report of each quarter has no prior peer. Perturb a non-available
    # peer, including a fabricated same-day filing, and check for leakage.
    for _,block in d[d.status=='eligible'].groupby('quarter'):
        first = block.sort_values('cutoff').iloc[0]
        assert (f.loc[(f.quarter==first.quarter)&(f.ticker==first.ticker),'n_peers']==0).all()
    assert len(d)==75
    sample = d[(d.status=='eligible') & (d.quarter=='2025Q1')].copy()
    target = sample[sample.ticker=='HCA'].iloc[0]
    assert target.cutoff == '2025-04-25'
    sample.loc[sample.ticker=='THC','periodic'] = target.cutoff
    sample.loc[sample.ticker=='THC','surprise'] = 1e6
    check = predict(sample)
    lhs = check[check.ticker=='HCA'].reset_index(drop=True)
    rhs = f[(f.quarter=='2025Q1')&(f.ticker=='HCA')].reset_index(drop=True)
    pd.testing.assert_frame_equal(lhs,rhs)


def run(verify):
    d = assemble(*read())
    f, diagnostic, control, summary = score_all(d)
    verify_structure(d,f)
    for name,table in [('calendar',d),('forecasts',f),('infeasible',diagnostic),('count_control',control),('scores',summary)]:
        path = OUT/(name+'.csv')
        if verify:
            saved = pd.read_csv(path,keep_default_na=False,na_values=[''])
            copy = table.replace('',np.nan)
            pd.testing.assert_frame_equal(saved,copy,check_dtype=False,rtol=1e-10,atol=1e-10)
        else:
            table.to_csv(path,index=False)
    print(summary.to_string(index=False))
    print(pd.crosstab(d.ticker,d.status))
    print(pd.crosstab(f[f.endpoint=='labour'].ticker,f[f.endpoint=='labour'].n_peers))
    if verify:
        print('Verified dated filings, facts, peer sets, predictions, scores and fallback.')

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    run(parser.parse_args().verify)

