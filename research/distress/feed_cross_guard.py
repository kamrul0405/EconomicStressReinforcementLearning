"""Timing controls and exposure of frozen purchasing plans to rental fees."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from feed_cross import observe,threshold
from feed_eval import D,panel,components,write,nn,SEEDS,np,pd
from feed_fitted import backward
from itertools import product
import argparse
def fixed(s,i):
    tr=observe(panel(s,i,True,True),63)
    org=panel(s,i,False,True)
    meta=org['meta'].drop_duplicates(['origin','parent'])
    prices=lambda a: components(tr,a,1,1)[:,0].sum()
    grid=list(product(np.arange(12)/10,np.arange(12)/10,[1,2,3]))
    param=min(grid,key=lambda p: prices(threshold(tr,p)))
    with np.load(D/'latency'/f'{s}_1_{i}'/'ppo_3600.npz') as z:
        networks=dict(z)
    rows=[]
    for m in (7,28,63):
        test=observe(org,m)
        fit,act=backward(tr,test,0,1,False)
        j=np.argmin([prices(a) for a in fit])
        for model,actions in [('rule',[threshold(test,param)]),('fitted',[act[j]]),('ppo',nn(test,networks,1,0,0))]:
            for seed,x in zip(SEEDS if model=='ppo' else [0],actions):
                cost=components(test,x,1,1)
                for r,v in zip(meta.itertuples(),cost):
                    rows.append([s,i,m,model,seed,r.parent,r.origin,*v])
    return rows

def run(verify):
    f=pd.read_csv(D/'cross_ledger.csv')
    frozen=pd.DataFrame([row for s in ['MRI','CT'] for i in range(8) for row in fixed(s,i)],columns=f.columns[:-1])
    ix='service fold mask method seed region period'.split()
    assert not frozen.duplicated(ix).any()
    def base(x):return x[x['mask']==63].set_index(ix).sort_index().bill
    pd.testing.assert_series_equal(base(f),base(frozen),atol=1e-6,rtol=1e-8)
    ref=pd.read_csv(D/'timing_schedules.csv')
    stats=[];breaks=[];fees=[]
    for s in ['CT','MRI']:
        rng=np.random.default_rng(721446)
        w=rng.multinomial(34,np.ones(34)/34,10000)
        r=rng.multinomial(6,np.ones(6)/6,10000)
        def draws(x):return ((w@x)*r).sum(1)
        for mode,h in [('matched',f),('fixed',frozen)]:
            g=h[h.service==s]
            def cube(k,m,col):
                t=g[(g.method==k)&(g['mask']==m)].groupby(['region','seed'])[col].sum().unstack()
                assert t.shape[0]==34 and not t.isna().any().any()
                return np.broadcast_to(t.values,(34,6))
            for k in ['ppo','fitted','rule']:
                for col in ['bill','buy','rent']:
                    x,y=[cube(k,m,col) for m in [7,28]]
                    if k=='ppo' and mode=='fixed':
                        for m,v in [(7,x),(28,y)]:
                            prev=ref[(ref.service==s)&(ref['mode']=='fixed')&(ref['mask']==m)]
                            np.testing.assert_allclose(v.sum()/6,prev[dict(bill='bill',buy='buys',rent='rental')[col]].item(),rtol=1e-8)
                    assert (draws(y)>0).all()
                    ci=np.quantile(100*(draws(x)/draws(y)-1),[.025,.975])
                    stats.append([s,mode,k,col,x.sum()/6,y.sum()/6,100*(x.sum()/y.sum()-1),*ci])
            # Use the early deployment. Score realised quantities without re-optimising.
            P,Q=cube('ppo',7,'bill'),cube('fitted',7,'bill')
            R,T=cube('ppo',7,'rent'),cube('fitted',7,'rent')
            delta=(P-Q).sum(); slope=(R-T).sum()
            cross=.6-delta/slope
            np.testing.assert_allclose((P+(cross-.6)*R).sum(),(Q+(cross-.6)*T).sum(),atol=1e-7)
            region_gap=(P-Q).mean(1);region_slope=(R-T).mean(1)
            den=region_slope.sum()-region_slope
            leave=.6-(region_gap.sum()-region_gap)/den
            breaks.append([s,mode,cross,100*(cross/.6-1),leave.min(),leave.max(),
                          int(((leave>=.45)&(leave<=.75)).sum())])
            for price in [.45,.6,.75]:
                a=P+(price-.6)*R;b=Q+(price-.6)*T
                ci=np.quantile(100*(1-draws(a)/draws(b)),[.025,.975])
                fees.append([s,mode,price,100*(1-a.sum()/b.sum()),*ci,
                             int((a.mean(1)<b.mean(1)-1e-7).sum())])
    for label,ls,cols in [('control',stats,'service mode method variable early late change low high'),
                          ('breaks',breaks,'service mode fee pct loo_min loo_max in_band'),
                          ('fees',fees,'service mode fee saving low high cheaper_regions')]:
        tab=pd.DataFrame(ls,columns=cols.split())
        write(tab,'cross_'+label,verify)
        print(tab.round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    run(p.parse_args().verify)

