"""Disentangle policy choice, capacity visibility and earlier purchasing reports."""
import argparse
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from itertools import product
from scipy.stats import t
from feed_eval import D,pd,np,write
def capacity(verify):
    root=D.parents[1]
    panel=pd.concat([pd.read_csv(root/f'closure_{key}_results.csv') for key in ('ppo','mdp')])
    v=panel[panel.policy.str.startswith(('PPO','Double'))].pivot(index=['seed','context'],columns='policy',values='npv')
    assert v.shape==(60,4) and not v.isna().any().any()
    optimal=panel[panel.policy=='Exact financial DP'].npv.mean()
    out=[]
    for key,a,b in [('PPO','PPO full','PPO capacity-masked'),
                   ('Double Q','Double Q full','Double Q capacity-masked'),
                   ('visible vs algorithm','Double Q full','PPO capacity-masked'),
                   ('both visible','PPO full','Double Q full')]:
        pairs=(v[a]-v[b]).groupby(level='seed').mean()
        assert len(pairs)==5
        avg=pairs.mean()
        half=t.ppf(.975,4)*pairs.sem()
        out.append([key,v[a].mean(),v[b].mean(),100*avg/v[b].mean(),100*v[a].mean()/optimal,
                   avg,avg-half,avg+half,(pairs>0).sum(),int((v[a]>v[b]+1e-9).sum()),int((v[a]<v[b]-1e-9).sum())])
    frame=pd.DataFrame(out,columns='test informed reference gain_pct of_dp gap low high positive_seeds wins losses'.split())
    print(frame.round(6).to_string(index=False))
    write(frame,'cross_capacity',verify)

    # Symmetric two-factor attribution across the four trained policies.
    # Match context mix, not transition budgets. No inference to all learners.
    u=panel[panel.policy.str.startswith(('PPO','Double'))]
    records=[]
    for name,h in [('all',u)]+[(str(float(k)),z) for k,z in u.groupby('rho')]:
        means=h.groupby(['seed','policy']).npv.mean().unstack()
        x,y,z,w=[means[k] for k in ('Double Q capacity-masked','Double Q full',
                                    'PPO capacity-masked','PPO full')]
        info=.5*((y-x)+(w-z))
        model=.5*((z-x)+(w-y))
        np.testing.assert_allclose(info+model,w-x)
        np.testing.assert_allclose(info-model,y-z)
        for seed in means.index:
            records.append([name,seed,x[seed],y[seed],z[seed],w[seed],info[seed],model[seed]])
    d=pd.DataFrame(records,columns='persistence seed q_hidden q_full ppo_hidden ppo_full information algorithm'.split())
    write(d,'cross_attribution',verify)
    print(d.groupby('persistence')[['information','algorithm']].mean())
    print('Order-averaged information share',100*info_share(d[d.persistence=='all']))

def info_share(g):
    return g.information.mean()/(g.information.mean()+g.algorithm.mean())

def scores(verify):
    f=pd.read_csv(D/'cross_ledger.csv')
    grids=pd.read_csv(D/'cross_grid.csv')
    estimates=[];stress=[]
    for name,g in f.groupby('service'):
        rng=np.random.default_rng(721446)
        w=rng.multinomial(34,np.ones(34)/34,10000)
        r=rng.multinomial(6,np.ones(6)/6,10000)
        def scored(x):return ((w@x)*r).sum(1)
        def arr(m,k,col='bill'):
            z=g[(g['mask']==m)&(g.method==k)].groupby(['region','seed'])[col].sum().unstack()
            assert len(z)==34 and not z.isna().any().any()
            return np.broadcast_to(z.to_numpy(),(34,6))
        for k in ['ppo','fitted','rule']:
            for m in (0,7,28,63):
                assert np.allclose(arr(m,k,'floor'),arr(0,'fitted','floor'))
                x=arr(m,k)
                if k=='fitted':
                    a=grids[(grids.service==name)&(grids['mask']==m)]
                    np.testing.assert_allclose(a.bill.sum(),x.sum()/6)
                y=arr(28,k)
                for label,d in [('vs_later',y),('vs_fitted',arr(m,'fitted')),('vs_rule',arr(m,'rule')),('vs_slow_PPO',arr(28,'ppo'))]:
                    low,hi=np.quantile(100*(1-scored(x)/scored(d)),[.025,.975])
                    group=(d-x).mean(1)
                    loo=100*(1-(x.sum()-x.sum(1))/(d.sum()-d.sum(1)))
                    estimates.append([name,k,m,label,x.sum()/6,100*(1-x.sum()/d.sum()),low,hi,
                                  int((group>1e-7).sum()),min(loo),max(loo)])
            # Signed savings under alternative supplier prices without changing actions.
            for rent,buy,spot in product([.45,.6,.75],[1.8,2.4,3.0],[.8,1.,1.2]):
                def price(m):
                    return (rent*arr(m,k,'rent')+buy*arr(m,k,'buy')+spot*(arr(m,k,'spot')+arr(m,k,'overflow'))).sum()/6
                e,l=price(7),price(28)
                stress.append([name,k,rent,buy,spot,e,l,100*(1-e/l)])
    z=pd.DataFrame(estimates,columns='service method mask comparison cost saving low high cheaper_regions loo_min loo_max'.split())
    write(z,'cross_estimates',verify)
    print(z[(z['mask']==7)&(z.comparison.isin(['vs_later','vs_fitted','vs_rule']))].round(3).to_string(index=False))
    v=pd.DataFrame(stress,columns='service method rental purchase spot early later saving'.split())
    write(v,'cross_prices',verify)
    print(v.groupby(['service','method']).saving.agg(['min','max',lambda x: (x>0).sum()]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    verify=p.parse_args().verify
    capacity(verify);scores(verify)

