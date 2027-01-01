"""Who benefits from accelerated reporting? Paired NHS England activity replay.
Retain all calendar windows. Aggregate policy seeds before treating a group as one unit.
No impact on actual budgets, activity or patients is estimated.
"""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

BASE=Path('results/scarcity/feed')
OUT=Path('results/distribution')
tol=1e-6

def save(name,df,verify):
    p=OUT/(name+'.csv')
    if verify:
        pd.testing.assert_frame_equal(df.reset_index(drop=True),pd.read_csv(p),check_dtype=False,atol=1e-7,rtol=1e-9)
    else:
        df.to_csv(p,index=False,float_format='%.12g')

def run(verify):
    OUT.mkdir(exist_ok=True)
    raw=pd.read_csv(BASE/'cross_ledger.csv')
    d=raw[raw['mask'].isin([7,28])].copy()
    key=['service','method','region','period']
    assert not d.duplicated(key+['mask','seed']).any()
    assert d.groupby('region').fold.nunique().max()==1
    np.testing.assert_allclose(d.bill,.6*d.rent+2.4*d.buy+d.spot+d.overflow,rtol=1e-9)
    pair=d.pivot(index=key+['seed'],columns='mask',values='bill')
    assert pair.notna().all().all()
    assert (pair.groupby(level=key).size().values==np.where(pair.groupby(level=key).size().index.get_level_values('method')=='ppo',6,1)).all()
    x=pair.groupby(level=key).mean().rename(columns={7:'early',28:'late'}).reset_index()
    x.columns.name=None
    x['delta']=x.late-x.early
    assert x.groupby(['service','region','period']).method.nunique().min()==3
    save('group_window',x,verify)
    summary=[];history=[];coverage=[];launch=[]
    for (service,method),g in x.groupby(['service','method']):
        c=g.groupby('region')[['early','late','delta']].sum()
        assert len(c)==34
        a=c.delta;win=a[a>tol].sum();loss=-a[a< -tol].sum()
        assert abs(win-loss-a.sum())<1e-5
        exact=100*a.sum()/c.late.sum()
        r=pd.read_csv(BASE/'cross_control.csv')
        test=r[(r.service==service)&(r.method==method)&(r['mode']=='matched')&(r.variable=='bill')].iloc[0]
        np.testing.assert_allclose(exact,-test.change,atol=1e-7)
        summary.append([service,method,exact,sum(a>tol),sum(a< -tol),sum(abs(a)<=tol),win,loss,100*loss/win,100*(a/c.late).median()])
        for per,b in g.groupby('period'):
            history.append([service,method,per,len(b),sum(b.delta>tol),100*b.delta.sum()/b.late.sum()])
        # First May-October window to same months a year later, with six months between.
        y=g.pivot(index='region',columns='period',values='delta')[['2025-05','2026-05']].dropna()
        selected=y.iloc[:,0]>tol; savings=y.iloc[:,1]
        den=g[g.period=='2026-05'].set_index('region').loc[y.index,'late'].sum()
        launch.append([service,method,len(y),sum(selected),sum(savings[selected]>tol),sum(savings>tol),
                       100*savings[selected].sum()/den,100*savings.sum()/den])
    for service,g in x.groupby('service'):
        q=g.groupby(['region','method']).delta.sum().unstack()
        a=g.pivot(index=['region','period'],columns='method',values='delta')
        stable=a.groupby('region').min()
        complete=a.groupby('region').size()==3
        coverage.append([service,len(q),sum((q>tol).all(axis=1)),sum((q>tol).any(axis=1)),sum((q< -tol).all(axis=1)),
                         sum(complete),sum(complete & (stable>tol).all(axis=1))])
    for name,rows,labels in [
        ('incidence',summary,'service method net_pct wins losses ties gain costlier offset_pct median_pct'),
        ('periods',history,'service method start groups wins net_pct'),
        ('breadth',coverage,'service groups all_methods any_method all_worse complete always_better'),
        ('rollout',launch,'service method comparable pilot_wins repeat_wins later_wins targeted_pct universal_pct')]:
        data=pd.DataFrame(rows,columns=labels.split())
        save(name,data,verify)
        print(data.round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    run(p.parse_args().verify)
