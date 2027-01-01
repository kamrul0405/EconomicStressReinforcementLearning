"""System-level stress: stable same-season site pairs, fixed pooled fallback."""
import argparse
import numpy as np
import pandas as pd
import diagnostic_policy as dp
from region_waits import O,save
YEARS=['2025-05','2026-05']
def paths():
    d=pd.read_csv(O/'regional.csv')
    m,a,q,tr,te,_=dp.episodes()
    use=dp.run((m,a,q,tr,te,None),*dp.BASE)
    # Retain complete consecutive reporting in both six-month windows under one parent.
    d=d[d.month.str[5:].astype(int).between(5,10)&(d.month>='2025-05')]
    mapping=d.groupby(['test','provider']).parent.agg(['first','nunique','count']).reset_index()
    mapping=mapping.query('nunique==1 and count==12')
    use=use[use.origin.isin(YEARS)].copy()
    use['baseline']=a[use.index,:9].mean(1)
    use['idx']=use.index
    use=use.merge(mapping,on=['provider','test'],validate='m:1').rename(columns={'first':'parent'})
    use=use[use.groupby(['test','provider']).origin.transform('size')==2]
    use=use[use.groupby(['test','parent']).provider.transform('nunique')>=2]
    for test,g in use.groupby('test'):
        g=g.sort_values(['parent','provider','origin'])
        m0=g.iloc[::2];n=len(m0)
        assert (m0.provider.to_numpy()==g.iloc[1::2].provider.to_numpy()).all()
        groups,labels=pd.factorize(m0.parent)
        b=g.baseline.to_numpy().reshape(n,2,1)
        w=.1*b
        load=np.maximum(a[g.idx,12:].reshape(n,2,6)-b,0)
        act=np.array([list(x) for x in g.actions]).reshape(n,2,6)
        spot=np.where(act=='W',load,np.maximum(0,load-w))
        fee=((act=='B')*2.4+(act=='R')*.6)*w
        np.testing.assert_allclose(((fee+spot).sum(2)/w[...,0]).ravel(),g.use,atol=1e-9)
        fixed=np.maximum(load-w,0)
        strategies={'adaptive':(spot,fee),'wait':(load,0*load),'buy':(fixed,w*2.4),
                    'rent':(fixed,6*w*.6)}
        # Guarantee 1/4 of the paired-average block for each site and month.
        yield test,m0,groups,labels,w.mean(1).ravel(),load,strategies

def totals(a,idx):
    out=np.zeros((idx.max()+1,*a.shape[1:]))
    np.add.at(out,idx,a)
    return out

def gaps(z,c,groups,average,scale):
    # z: sites x years x months. One common cap across the two years.
    return np.maximum(totals(z,groups)-scale*totals(average,groups)[:,None,None]-c,0)

def placebo(spot,groups,w,scale,seed,n=2000):
    # Whole May-October paths exchange years within each provider, not individual months.
    rng=np.random.default_rng(seed)
    swap=rng.integers(0,2,(n,len(groups)),dtype='i')
    by_time=np.zeros(n)
    for k in np.unique(groups):
        mask=groups==k; pair=spot[mask]
        cap=w[mask].sum()*scale
        first=pair[:,0].sum(0)+swap[:,mask]@(pair[:,1]-pair[:,0])
        second=pair.sum((0,1))-first
        by_time+=np.maximum(first-cap,0).sum(1)+np.maximum(second-cap,0).sum(1)
    # Provider labels permuted jointly with their block sizes and both observed histories.
    by_place=np.array([gaps(spot,0,rng.permutation(groups),w,scale).sum() for _ in range(n)])
    return by_time,by_place

def main(verify):
    rows=[];shuffles=[];pools=[]
    for test,sites,grp,labels,w,load,strategies in paths():
        for scale in [.5,1.,1.5]:
            for name,(demand,fee) in strategies.items():
                short=gaps(demand,0,grp,w,scale)
                base=fee.sum()+demand.sum()
                # Compare same total slot count vs new external supply.
                for option in (['none','outside','carve','pooled_extra'] if name=='adaptive' else ['none']):
                    reserve=np.minimum(demand,.25*w[:,None,None])
                    cost=base
                    if option=='none': gap=short
                    else:
                        cost+=.05*12*w.sum()
                        if option=='pooled_extra': gap=gaps(demand,0,grp,w,scale+.25)
                        else: gap=gaps(demand-reserve,0,grp,w,scale-(.25 if option=='carve' else 0))
                    if option=='carve': assert np.all(gap>=short-1e-8)
                    if option=='outside': assert np.all(gap<=short+1e-8)
                    if option=='pooled_extra': assert np.all(gap<=gaps(demand-reserve,0,grp,w,scale)+1e-8)
                    lost=gap.sum()
                    # Cancel unfilled spot payments; equal-volume fallback costs 2 per uncovered scan.
                    rows.append([test,len(sites),len(labels),scale,name,option,load.sum(),demand.sum(),lost,
                                 100*lost/load.sum(),cost,cost-lost,cost+lost,(gap>1e-8).sum(),gap.size])
                    if option=='none' and name=='adaptive':
                        for j,k in enumerate(labels):
                            pools.append([test,scale,k,int((grp==j).sum()),w[grp==j].sum(),load[grp==j].sum(),short[j].sum()])
                        for timing,null in zip(['year_swap','parent_swap'],placebo(demand,grp,w,scale,412)):
                            p=100*null/load.sum()
                            shuffles.append([test,scale,timing,100*lost/load.sum(),p.mean(),*np.quantile(p,[.025,.975]),
                                             100*(lost-null.mean())/load.sum(),int((null>=lost-1e-8).sum()),len(null)])
    results=pd.DataFrame(rows,columns='test providers pools cap rule guarantee excess spot uncovered pct unlimited_cost limited_cost restored_cost binding cells'.split())
    drift=pd.DataFrame(shuffles,columns='test cap design observed mean lo hi gap_pp at_least draws'.split())
    save('pool_cost',results,verify);save('placebos',drift,verify)
    save('pool_detail',pd.DataFrame(pools,columns='test cap parent sites block excess uncovered'.split()),verify)
    print(results[results.cap==1].round(3).to_string(index=False))
    print(drift.round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
