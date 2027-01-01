"""End-of-contract stress for frozen NHS imaging orders. See network_risk.md."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from feed_cross import observe, threshold
from feed_fitted import backward
from feed_eval import D, panel, components, nn, SEEDS
from feed_timing import ages

OUT=Path('results/network_risk')
KEY=['service','fold','mask','method','seed','region','period']

def replay():
    canonical=pd.read_csv(D/'cross_ledger.csv')
    canonical=canonical[canonical['mask'].isin([7,28])].set_index(KEY).sort_index()
    tuning=pd.read_csv(D/'cross_fit.csv')
    frame=pd.read_csv(D.parent/'modalities.csv')
    rows=[]
    for service in ['MRI','CT']:
        activity=frame[frame.test==service].pivot(index='provider',columns='month',values='activity')
        for fold in range(8):
            tr=panel(service,fold,True,True); te=panel(service,fold,False,True)
            assert tr['meta'].origin.max()=='2024-09'
            for k in ['provider','parent']:
                assert not set(tr['meta'][k])&set(te['meta'][k])
            meta=te['meta'].drop_duplicates(['origin','parent'])
            with np.load(D/'latency'/f'{service}_1_{fold}'/'ppo_3600.npz') as z:
                actors=[nn(te,dict(z),1,k,k) for k in range(3)]
            # Generate all orders before attaching any post-contract activity.
            orders={}
            for mask in (7,28):
                a,b=observe(tr,mask),observe(te,mask)
                param=tuning[(tuning.service==service)&(tuning.fold==fold)&(tuning['mask']==mask)].squeeze()
                _,test=backward(a,b,0,1,False)
                orders[mask,'fitted',0]=test[round(10*(param.multiplier-1))]
                orders[mask,'rule',0]=threshold(b,(param.buy_cut,param.rent_cut,param.until))
                acts=np.stack([actors[k][:,:,t] for t,k in enumerate(ages(mask))],axis=2)
                for seed,act in zip(SEEDS,acts): orders[mask,'ppo',seed]=act
            w=te['w']
            # Match the same provider IDs, even if the next window changes membership.
            follow=np.full((len(w),6),np.nan)
            for start,g in te['meta'].groupby('origin'):
                if start=='2026-05': continue
                end=pd.Period(start)+6
                months=pd.period_range(end,periods=6,freq='M').astype(str)
                assert end>pd.Period(start)+5 and months[-1]<='2026-10'
                follow[g.index]=activity.loc[g.provider,months].to_numpy()
            # Freeze sample across all carry horizons; no partial pooling after attrition.
            valid=np.bincount(te['id'],weights=(~np.isfinite(follow)).any(1))==0
            unit=w[:,None]
            assert not np.any(follow<0)
            base=10*unit
            updated=np.zeros_like(base)
            for start,g in te['meta'].groupby('origin'):
                months=pd.period_range(pd.Period(start)-3,periods=9,freq='M').astype(str)
                baseline_window=activity.loc[g.provider,months]
                assert not baseline_window.isna().any().any()
                updated[g.index,0]=baseline_window.mean(axis=1).values
            possible=np.minimum(unit,np.maximum(follow-base,0))
            rebase=np.minimum(unit,np.maximum(follow-updated,0))
            for (mask,method,seed),act in orders.items():
                v=components(te,act,1,1)
                owned=(act==2).any(1)
                def group(q):
                    counts=np.zeros((len(meta),6))
                    np.add.at(counts,te['id'],q*owned[:,None])
                    return counts
                use=group(possible); alt=group(rebase)
                np.testing.assert_allclose(np.bincount(te['id'],weights=w*owned),v[:,2])
                assert (use[valid]<=v[valid,2,None]+1e-7).all()
                for j,g in enumerate(meta.itertuples()):
                    rows.append([service,fold,mask,method,seed,g.parent,g.origin,v[j,0],v[j,2],int(valid[j]),
                                 *(use[j] if valid[j] else np.zeros(6)),*(alt[j] if valid[j] else np.zeros(6))])
    raw=pd.DataFrame(rows,columns=KEY+['bill','buy','matched']+[f'{a}{i}' for a in ['use','reset'] for i in range(1,7)])
    check=raw.set_index(KEY).sort_index()
    assert not check.index.has_duplicates and check.index.equals(canonical.index)
    np.testing.assert_allclose(check[['bill','buy']],canonical[['bill','buy']],rtol=1e-8,atol=1e-6)
    return raw

def summarise(raw):
    sample=raw[['service','period','region','matched']].drop_duplicates()
    assert not sample.duplicated(['service','period','region']).any()
    totals=sample.groupby(['service','period']).matched.agg(['size','sum']).reset_index()
    assert (totals[totals.period=='2026-05']['sum']==0).all()
    results=[];flat=[]
    for s,g in raw.groupby('service'):
        full=g.groupby(['mask','method','seed'])[['bill','buy']].sum().groupby(level=[0,1]).mean()
        pairs=[(k,7,k,28) for k in ['ppo','fitted','rule']]+[('ppo',7,k,7) for k in ['fitted','rule']]
        for k,i,l,j in pairs:
            x,y=full.loc[(i,k)],full.loc[(j,l)]
            flat.append([s,k,i,l,j,x.bill,y.bill,x.buy,y.buy,(x.bill-y.bill)/(x.buy-y.buy)])
        z=g[g.matched==1]
        for period,t in [('pooled',z),*z.groupby('period')]:
            grouped=t.groupby(['region','mask','method','seed']).sum(numeric_only=True)
            n=t.region.nunique()
            rng=np.random.default_rng(17061)
            w=rng.multinomial(n,np.full(n,1/n),10000)
            seeds=rng.multinomial(6,np.full(6,1/6),10000)
            def cube(k,i,c):
                m=grouped.xs((i,k),level=('mask','method'))[c].unstack('seed')
                assert len(m)==n and not m.isna().any().any()
                return np.broadcast_to(m.values,(n,6))
            cases=[('use',.6),('use',1.),('reset',.6)]
            for name,price in cases:
                for k,i,l,j in pairs:
                    a,b=cube(k,i,'bill'),cube(l,j,'bill')
                    delta=b-a
                    for h in range(7):
                        if h: delta=delta+price*(cube(k,i,name+str(h))-cube(l,j,name+str(h)))
                        # Original comparator bill at 6 months is always the denominator.
                        den=b.sum()
                        boot=100*((w@delta)*seeds).sum(1)/((w@b)*seeds).sum(1)
                        lo,hi=np.percentile(boot,[2.5,97.5])
                        results.append([s,period,name,price,k,i,l,j,h,n,b.sum()/6,delta.sum()/6,
                                        100*delta.sum()/den,lo,hi,int((delta.mean(1)>1e-7).sum())])
    scores=pd.DataFrame(results,columns='service period baseline credit method mask comparator other_mask months n reference_bill net_advantage pct low high groups_better'.split())
    fixed=pd.DataFrame(flat,columns='service method mask comparator other_mask bill reference_bill bought reference_bought break_even_credit'.split())
    # Independently reconcile every pooled contrast with the sum of the two
    # standalone windows, and every static crossover with net-cost equality.
    cols=['baseline','credit','service','method','mask','comparator','other_mask','months']
    annual=scores[scores.period!='pooled'].groupby(cols)[['reference_bill','net_advantage']].sum().sort_index()
    pooled=scores[scores.period=='pooled'].set_index(cols)[['reference_bill','net_advantage']].sort_index()
    pd.testing.assert_frame_equal(annual,pooled,atol=1e-7,rtol=1e-8)
    np.testing.assert_allclose(fixed.bill-fixed.bought*fixed.break_even_credit,
                               fixed.reference_bill-fixed.reference_bought*fixed.break_even_credit)
    return dict(coverage=totals,credit=fixed,sensitivity=scores)

def main(verify):
    if not verify: OUT.mkdir(parents=True,exist_ok=True)
    raw=replay()
    tabs=summarise(raw)
    for name,t in tabs.items():
        path=OUT/(name+'.csv')
        if verify:
            pd.testing.assert_frame_equal(t,pd.read_csv(path),check_dtype=False,rtol=1e-8,atol=1e-7)
        else:
            t.to_csv(path,index=False,float_format='%.12g')
    print('Matched first six-month bills and commitments:',len(raw))
    print(tabs['coverage'].to_string(index=False))
    print(tabs['credit'].round(4).to_string(index=False))
    x=tabs['sensitivity']
    f=x[(x.period=='pooled')&(x.baseline=='use')&(x.credit==.6)&x.months.isin([0,3,6])]
    print(f[['service','method','comparator','other_mask','months','pct','low','high','groups_better']].round(3).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)

