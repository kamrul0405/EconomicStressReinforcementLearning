"""Report-timing intervention using archived policies. No fit or checkpoint selection."""
from feed_eval import panel, nn, check, components, SEEDS, D, write
import numpy as np
import pandas as pd
import argparse

def ages(mask):
    # Before action t the ordinary report ends at t-3. A fast update
    # carries the whole three-month window ending t-1; never forget it.
    latest = -3
    age = []
    for t in range(6):
        latest = max(latest, t - (1 if mask & (1 << t) else 3))
        age.append(t-1-latest)
    return age

def replay(service, fold):
    env = panel(service, fold, False, True)
    train = panel(service, fold, True, True)
    assert train['meta'].origin.max() == '2024-09'
    assert not set(train['meta'].provider) & set(env['meta'].provider)
    assert not set(train['meta'].parent) & set(env['meta'].parent)
    meta = env['meta'].drop_duplicates(['origin','parent'])
    assert np.array_equal(meta.index, np.unique(env['id'],return_index=True)[1])
    with np.load(D/'latency'/f'{service}_1_{fold}'/'ppo_3600.npz') as z:
        weights = dict(z)
    records = []; decisions={}
    # Compare matched age-specific actors with keeping just the fresh actor.
    for mode in ('switch','fixed','middle_actor'):
        acts = [nn(env,weights,1,k if mode=='switch' else int(mode=='middle_actor'),k) for k in range(3)]
        for mask in range(64):
            lag = ages(mask)
            raw = np.stack([acts[k][:,:,t] for t,k in enumerate(lag)],axis=2)
            for seed, action in zip(SEEDS,raw):
                # components accounts for the absorbing effect of a purchase
                v = components(env,action,1,1)
                check(env,action,1,0,1,v[:,0])
                if mask in (7,28):
                    hit=action==2
                    decisions[mode,mask,seed]=np.where(hit.any(1),hit.argmax(1)+1,0)
                    # Independent chronological audit of every group: no cumulative mask.
                    owned=np.zeros(len(action),bool)
                    cash=np.zeros_like(v)
                    for t in range(6):
                        rent=(~owned)&(action[:,t]==1)
                        buy=(~owned)&(action[:,t]==2)
                        residual=np.maximum(0,env['d'][:,t]-(rent|owned))
                        totals=lambda u:np.bincount(env['id'],weights=u*env['w'])
                        spot=totals(residual)
                        extra=np.maximum(0,spot-env['tot'])
                        cash[:,1:]+=np.stack((totals(rent),totals(buy),spot,extra),axis=1)
                        cash[:,0]+=totals(.6*rent+2.4*buy)+spot+extra
                        owned|=buy
                    np.testing.assert_allclose(cash,v,atol=1e-7)
                np.testing.assert_allclose(v[:,1:]@[.6,2.4,1,1],v[:,0])
                for r,vals in zip(meta.itertuples(),v):
                    records.append((service,mode,mask,fold,r.parent,r.origin,seed,*vals))
    audit=[]
    for mask in [7,28]:
        for seed in SEEDS:
            a,b=[decisions[k,mask,seed] for k in ('switch','fixed')]
            audit.append([service,fold,mask,seed,len(a),int((a!=b).sum()),int(((a>0)&(b==0)).sum()),
                          int(((b>0)&(a==0)).sum()),int(((a>0)&(b>0)&(a!=b)).sum())])
    return audit,pd.DataFrame(records,columns='service mode mask fold region period seed paid rental buy spot overflow'.split())

def analyse(g,service,mode):
    idx = ['region','seed']
    cost = g.pivot_table(index=idx,columns='mask',values='paid',aggfunc='sum')
    assert not cost.isna().any().any() and list(cost.columns)==list(range(64))
    n = g.region.nunique()
    assert n==34 and len(cost)==n*len(SEEDS)
    a = cost.to_numpy().reshape(n,len(SEEDS),64)
    rng = np.random.default_rng(365119)
    w = rng.multinomial(n,np.full(n,1/n),10000)
    r = rng.multinomial(6,np.full(6,1/6),10000)
    def total(x):return ((w@x)*r).sum(1)
    base = total(a[:,:,0])
    rows=[]
    for title,early,late in [('equal_age',7,28),('middle',28,0),('one_vs_five',1,62),('full',63,0),('first',1,0),('last',32,0),
       ('first_three',7,0),('last_three',56,0),('front_vs_back',7,56),
       ('first_vs_last',1,32),('five_more',63,1),('alternating',21,0),
       ('omit_first',62,0),('first_added_last',63,62)]:
        delta=a[:,:,late]-a[:,:,early]
        ci=np.percentile(100*total(delta)/base,[2.5,97.5])
        b=g[g['mask'].isin([early,late])].groupby(['period','mask']).paid.sum().unstack()
        sg=100*delta.sum(0)/a[:,:,0].sum(0)
        rows.append([service,mode,title,100*delta.sum()/a[:,:,0].sum(),*ci,
                     (delta.mean(1)>1e-7).sum(),int((b[late]>b[early]).sum()),sg.min(),sg.max()])
    # Exact marginal contribution over all insertion orders (all coalitions).
    from math import comb
    val=a.sum((0,1)); credit=[]
    for i in range(6):
        bit=1<<i
        credit.append(sum((val[m]-val[m+bit])/(6*comb(5,bin(m).count('1')))
                      for m in range(64) if not m&bit))
    np.testing.assert_allclose(sum(credit),val[0]-val[63],atol=1e-6)
    return rows,[[service,mode,i+1,100*c/val[0]] for i,c in enumerate(credit)]

def compare(g,service,mode):
    # Equal counts at each age, shifting the fast block by two decisions.
    assert sorted(ages(7))==sorted(ages(28))==[0,0,0,1,2,2]
    seed=np.random.default_rng(365119)
    w=seed.multinomial(34,np.full(34,1/34),10000)
    r=seed.multinomial(6,np.full(6,1/6),10000)
    rows=[]
    for field in ['paid','rental','buy','spot','overflow']:
        y=g.pivot_table(index=['region','seed'],columns='mask',values=field,aggfunc='sum')
        a,b=[y[m].to_numpy().reshape(34,6) for m in (7,28)]
        draws=lambda v: ((w@v)*r).sum(1)
        den=draws(b)
        if field=='overflow':
            # Regions can have zero overflow. Use absolute differences for every draw.
            ci=draws(a-b)/6
            units='absolute'
        else:
            assert (den>0).all()
            ci=100*(draws(a)/den-1)
            units='percent'
        lo,hi=np.percentile(ci,[2.5,97.5])
        rows.append([service,mode,field,a.sum()/6,b.sum()/6,100*(a.sum()/b.sum()-1),
                     units,lo,hi,int((a.mean(1)<b.mean(1)-1e-7).sum())])
    return rows

def main(verify):
    assert ages(1)==[0,1,2,2,2,2] and ages(7)==[0,0,0,1,2,2] and ages(56)==[2,2,2,0,0,0]
    ref=pd.read_csv(D/'latency_replay.csv')
    audit=[];mechanism=[];summary=[];credits=[];schedules=[]
    for service in ('MRI','CT'):
        pieces=[replay(service,i) for i in range(8)]
        for counts,_ in pieces:audit.extend(counts)
        f=pd.concat([frame for _,frame in pieces],ignore_index=True)
        keys=['fold','region','period','seed']
        assert not f.duplicated(keys+['mode','mask']).any()
        for mask,lag in [(0,2),(63,0)]:
            x=f[(f['mask']==mask)&(f['mode']=='switch')].set_index(keys).paid.sort_index()
            y=ref[(ref.service==service)&(ref.lag==lag)].set_index(keys).paid.sort_index()
            pd.testing.assert_series_equal(x,y,rtol=1e-8,atol=1e-7)
        for mode,g in f.groupby('mode'):
            s,c=analyse(g,service,mode)
            summary+=s; credits+=c;mechanism+=compare(g,service,mode)
            sums=g.groupby('mask')[['paid','rental','buy','spot','overflow']].sum()/6
            for m,row in sums.iterrows():
                schedules.append([service,mode,m,bin(m).count('1'),*row,
                                  100*(1-row.paid/sums.loc[0,'paid'])])
    checks=pd.DataFrame(audit,columns='service fold mask seed windows different switch_only fixed_only changed_time'.split())
    assert (checks.different==checks.switch_only+checks.fixed_only+checks.changed_time).all()
    write(checks,'timing_agreement',verify)
    print(checks.groupby(['service','mask'])[['windows','different','switch_only','fixed_only','changed_time']].sum().to_string())
    table=pd.DataFrame(summary,columns='service mode test pp low high regions periods minseed maxseed'.split())
    write(table,'timing_contrasts',verify)
    write(pd.DataFrame(credits,columns='service mode month pp'.split()),'timing_marginals',verify)
    write(pd.DataFrame(schedules,columns='service mode mask reports bill rental buys spot overflow saved'.split()),'timing_schedules',verify)
    detail=pd.DataFrame(mechanism,columns='service mode component early late percent_change interval_units low high groups_lower'.split())
    write(detail,'timing_mechanism',verify)
    print(detail.round(3).to_string(index=False))
    print(table[table.test.isin(['equal_age','one_vs_five'])].round(3).to_string(index=False))
    print(np.array(credits,dtype=object)[:,3].astype(float).round(3).reshape(-1,6))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)

