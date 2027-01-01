"""Independent liquidity check in USD millions: no time-series optimisation library.
Rebuild monthly deficits from a scalar ramp, then search a single final commitment."""
import numpy as np,pandas as pd
from network_budget import D,save
from math import comb
def path(t,late,delay=6,extra=0):
    cash=-4.-extra;out=[0.]*t+[cash]
    opening=t+6+delay*late
    for m in range(t+1,145):
        age=m-opening
        if age<=0:cash-=.025
        elif age<=12:cash-=(12-age)/360
        elif m<=t+120:cash+=.1*min(1,(age-12)/12)
        out.append(cash)
    return np.array(out)
def run(verify):
    d=pd.read_csv(D/'decisions.csv').query('aligned==1')
    results=[]; detail=[]
    for case,limit,delay,extra in [('base',110,6,0),('budget109',109,6,0),('delay12',110,12,0),('overrun5',110,6,.2)]:
        g=d[d.scenario==case]
        early=path(0,0,delay,extra);late=path(0,1,delay,extra)
        def cash(k,a):return (80-k)*early+k*late+5*sum(np.minimum(path(j,0,delay,extra),path(j,1,delay,extra)) for j in a)
        for r in g[(g.policy=='pool')&(g.feasible>0)].itertuples():
            np.testing.assert_allclose(-cash(r.late,list(map(int,r.plan.split(':')))).min(),r.worst_funding,atol=1e-7)
        ring=g[g.policy=='ring'].set_index('late')
        pool=g[g.policy=='pool'].set_index('late')
        block=g[g.policy=='block'].set_index('late')
        assert ring.loc[0].feasible>0
        # Local feasibility per 25-site division is equivalent to a pooled
        # one-date plan when all four divisions experience the same shock.
        for k in range(5):
            peaks=[-cash(k*20,[j]*4).min() for j in range(6,25)]
            need=min(peaks)
            assert (need<=4*limit+1e-7)==bool(block.loc[20*k].feasible)
            if k in (0,4):
                assert (need<=4*limit+1e-7)==bool(ring.loc[5*k].feasible)
            detail.append([case,k,need,max(0,need-4*limit),ring.loc[20].feasible==0 and k>0,pool.loc[k*20].feasible==0])
        for p in [.1,.2,.35]:
            for common in [0,.25,.5,.75,1.]:
                weights=np.array([comb(4,k)*p**k*(1-p)**(4-k) for k in range(5)])*(1-common)
                weights[0]+=common*(1-p);weights[4]+=common*p
                assert abs(weights.sum()-1)<1e-9 and np.isclose(weights@np.arange(5),4*p)
                risk_local=(1-weights[0])*(ring.loc[20].feasible==0)
                risk_pool=weights@(pool.loc[np.arange(5)*20].feasible==0).astype(float).values
                risk_block=weights@(block.loc[np.arange(5)*20].feasible==0).astype(float).values
                results.append([case,p,common,risk_local,risk_pool,risk_block])
    a=pd.DataFrame(results,columns='scenario probability correlation any_region_stuck pooled_stuck one_order_stuck'.split())
    z=pd.DataFrame(detail,columns='scenario divisions_late min_line_one_order gap_one_order ring_stuck pool_stuck'.split())
    save(a,'failure',verify);save(z,'liquidity',verify)
    print(a.query("probability==.2 and correlation in [0,.5,1]").to_string(index=False))
    print(z.query('scenario=="budget109"').to_string(index=False))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    run(p.parse_args().verify)