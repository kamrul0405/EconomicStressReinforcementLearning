"""Conditional procurement limits, resampling sites and PPO seeds jointly across years.
Everything is per million of the corresponding delayed excess-work bill. Never national spending.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import argparse
from distribution_check import save,OUT,BASE,tol

def simulate(verify):
    z=pd.read_csv(BASE/'cross_ledger.csv')
    raw=z[z['mask'].isin([7,28])]
    rows=[]
    summaries=pd.read_csv(OUT/'rollout.csv')
    for (service,method),x in raw.groupby(['service','method']):
        a=x.pivot(index=['region','seed','period'],columns='mask',values='bill')
        assert a.notna().all().all()
        sums=a.groupby(['region','period']).mean().groupby(level=0).sum()
        diff=sums[28]-sums[7]
        gross=1e6*diff.clip(lower=0).sum()/sums[28].sum()
        losses=-1e6*diff.clip(upper=0).sum()/sums[28].sum()
        net=gross-losses
        assert abs(net-1e6*(1-sums[7].sum()/sums[28].sum()))<1e-5

        # Selection must be made solely from the first period, with paired test outcomes in the third.
        w=a.unstack('period').dropna()
        assert len(w.index.unique('region'))==33
        seeds=w.index.unique('seed')
        n=len(seeds)
        assert len(w)==33*n
        b=w.reindex(pd.MultiIndex.from_product([w.index.unique('region'),seeds],names=w.index.names))
        def amounts(mask,period):
            return b[mask,period].values.reshape(33,n)
        pilot=amounts(28,'2025-05')-amounts(7,'2025-05')
        late=amounts(28,'2026-05')
        end=late-amounts(7,'2026-05')
        rng=np.random.default_rng(12033)
        B=10000
        # Every seed receives one vote in row 0 (point estimate). Within a draw the same
        # seed counts apply to all sites, schedules and periods; re-select the pilot sites.
        r=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),B)])/n
        weights=np.vstack([np.ones(33),rng.multinomial(33,np.full(33,1/33),B)])
        outside=(r@pilot.T<=tol)
        extra=(weights*outside).sum(1)
        denominator=(weights*(r@late.T)).sum(1)
        assert np.all(denominator>0)
        universal=1e6*(weights*(r@end.T)).sum(1)/denominator
        uplift=1e6*(weights*outside*(r@end.T)).sum(1)/denominator
        targeted=universal-uplift
        low,high=np.quantile(uplift[1:],[.025,.975])
        t=summaries[(summaries.service==service)&(summaries.method==method)].iloc[0]
        np.testing.assert_allclose([universal[0],targeted[0]],[t.universal_pct*1e4,t.targeted_pct*1e4],atol=.0001)
        assert extra[0]==33-t.pilot_wins
        rows.append([service,method,gross,losses,net,targeted[0],universal[0],uplift[0],low,high,int(extra[0]),uplift[0]/extra[0]])
    y=pd.DataFrame(rows,columns='service method gross all_offset net targeted universal incremental low high additional_groups per_additional_group'.split())
    save('investment',y,verify)
    print(y.round(1).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    simulate(p.parse_args().verify)
