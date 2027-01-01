"""One additional near-quarter, separated from historical results, previous day close only."""
import argparse
from market_panel import prices
from market_source import *
from market_challenge import ADD
from market_test import book,COST,HARD,save
from concurrent.futures import ThreadPoolExecutor
def form():
    fs=pd.concat([pd.read_csv(p/'features.csv') for p in [O,Path('results/market_challenge')]],ignore_index=True)
    calendar=prices('SPY').index
    day=calendar[-1];assert str(day.date())=='2026-09-30'
    cutoff=calendar[-6]
    fs=fs[(fs.filed<=str(cutoff.date())) & (pd.to_datetime(fs.period)>=day-pd.Timedelta(days=180))]
    fs=fs.sort_values('period').drop_duplicates('ticker',keep='last')
    z=[]
    for t in fs.ticker:
        if t in ['TECH','SEM']:continue
        p=prices(t)
        if calendar[-2] not in p.index or p.closing[calendar[-2]]<5:continue
        row=fs[fs.ticker==t].iloc[0].to_dict()
        row.update(entry='2026-09-30',exit='2026-12-30',ret=0,above5=1,
                   sample='challenge' if t in ADD else 'replication' if row['basket'].startswith('rep_') else 'original')
        z.append(row)
    legs=pd.concat([book(g,'chg')[0] for s,g in pd.DataFrame(z).groupby('sample')])
    legs[['sample','ticker','basket','entry','exit','filed','chg','w']].to_csv(O/'extra_weights.csv',index=False,float_format='%.12g')
    print('Positions',len(legs),'cutoff',cutoff)
def latest(t):
    u=f'https://query1.finance.yahoo.com/v8/finance/chart/{t}?period1=1790726400&period2=1798675200&interval=1d'
    j,h=save_quote(CACHE/(t+'_extra.gz'),u)
    x=j['chart']['result'][0];assert x['meta']['symbol']==t
    ix=pd.to_datetime(x['timestamp'],unit='s',utc=True).tz_convert('America/New_York').strftime('%Y-%m-%d')
    p=pd.Series(x['indicators']['adjclose'][0]['adjclose'],index=ix)
    return [t,p['2026-12-30']/p['2026-09-30']-1,u,h]
def test(verify):
    d=pd.read_csv(O/'extra_weights.csv')
    if not verify:
        with ThreadPoolExecutor(3) as ex:rows=list(ex.map(latest,d.ticker))
        pd.DataFrame(rows,columns=['ticker','ret','url','hash']).to_csv(O/'extra_returns.csv',index=False,float_format='%.12g')
    d=d.merge(pd.read_csv(O/'extra_returns.csv'),validate='1:1')
    assert len(d)==len(pd.read_csv(O/'extra_weights.csv')) and d.ret.notna().all()
    q=d.assign(pnl=d.w*d.ret).groupby('sample',as_index=False).agg(gross=('pnl','sum'),n=('ticker','size'))
    q['net']=q.gross-COST;q['hard']=q.gross-HARD
    print(q.to_string(index=False));print('mean net',q.net.mean())
    save('extra_result',q,verify)
from market_source import save as save_quote
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['form','price','verify'])
    t=p.parse_args().task
    if t=='form':form()
    else:test(t=='verify')
