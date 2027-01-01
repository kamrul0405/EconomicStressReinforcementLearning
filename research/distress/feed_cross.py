"""Independent control for the report-order replay: train Q on known schedules.
All decisions share one-month activation and the same group cash accounting."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from feed_eval import D, panel, SEEDS, components, write, nn, ledger
from feed_timing import ages
from feed_fitted import backward
from scipy.optimize import milp, Bounds, LinearConstraint
from itertools import product
import numpy as np
import pandas as pd
import argparse

def lower(w,d):
    """Clairvoyant group MILP, not available to the learner. Buy blocks same-month rent."""
    n=len(w); k=6*n
    gross=(w[:,None]*d).sum(0)
    # B[t,j] is the spot bill reduction at t from a buy or rental in column j.
    B=np.zeros((6,2*k))
    A=np.zeros((k,2*k))
    for i in range(n):
        for t in range(6):
            j=i*6+t
            A[j,i*6:j+1]=1
            A[j,j+k]=1
            B[t,i*6:j]=B[t,j+k]=w[i]*min(1,d[i,t])
    unit=np.repeat(w,6)
    objective=np.r_[np.r_[2.4*unit,.6*unit]-B.sum(0),np.ones(6)]
    matrix=np.block([[A,np.zeros((k,6))],[-B,-np.eye(6)]])
    lim=np.r_[np.ones(k),w.sum()-gross]
    z=milp(objective,integrality=np.r_[np.ones(2*k),np.zeros(6)],
           bounds=Bounds(0,np.r_[np.ones(2*k),np.full(6,np.inf)]),
           constraints=LinearConstraint(matrix,-np.inf,lim),options={'mip_rel_gap':0.})
    assert z.success and z.mip_gap<1e-7
    act=np.rint(2*z.x[:k]+z.x[k:2*k]).astype(int).reshape(n,6)
    e={'w':w,'d':d,'id':np.zeros(n,int),'tot':np.array([w.sum()])}
    cash=components(e,act,1,1)[0]
    np.testing.assert_allclose(cash[0],gross.sum()+z.fun,atol=1e-6)
    return cash

def checks():
    rng=np.random.default_rng(2107)
    for _ in range(8):
        w=np.array([3.]);d=rng.uniform(0,2,(1,6))
        e={'w':w,'d':d,'id':np.array([0]),'tot':w}
        exact=min(components(e,np.array([v]),1,1)[0,0] for v in product(range(3),repeat=6))
        np.testing.assert_allclose(lower(w,d)[0],exact,atol=1e-8)
    # With no residual activity, no purchase is needed. With persistent full
    # demand and one provider, buy now and use one unit of spot in month one.
    for v,expect in [(0.,0.),(1.,3.4)]:
        np.testing.assert_allclose(lower(np.ones(1),np.full((1,6),v))[0],expect)

def observe(e,mask):
    lag=ages(mask)
    # Check report end dates independently. No action sees its own outcome.
    for t in range(6):
        end=max([t-3]+[j-1 for j in range(t+1) if mask&(1<<j)])
        assert end==t-1-lag[t] and end<t
    return {**e,'x':np.stack([e['x'][j,:,i,:] for i,j in enumerate(lag)],1)[None],
            'use':np.stack([e['use'][j,:,i] for i,j in enumerate(lag)],1)[None]}

def threshold(e,params):
    buy,rent,until=params
    u=e['use'][0]
    return np.where((u>=buy)&(np.arange(6)<until),2,np.where(u>=rent,1,0))

def evaluate(s,i):
    tr=panel(s,i,True,True);te=panel(s,i,False,True)
    assert tr['meta'].origin.max()=='2024-09' and te['meta'].origin.min()=='2025-05'
    for col in ['parent','provider']:assert not set(tr['meta'][col])&set(te['meta'][col])
    meta=te['meta'].drop_duplicates(['origin','parent'])
    floor=[]
    for j in range(len(meta)):
        ix=te['id']==j
        floor.append(lower(te['w'][ix],te['d'][ix]))
    floor=np.array(floor)
    with np.load(D/'latency'/f'{s}_1_{i}'/'ppo_3600.npz') as npz:
        acts=[nn(te,dict(npz),1,k,k) for k in range(3)]
    rows=[];schedules=[];tuning=[]
    def record(m,method,seed,x):
        v=components(te,x,1,1)
        np.testing.assert_allclose(v[:,0],ledger(te,x,1,0,1)[0],atol=1e-7)
        assert (v[:,0]>=floor[:,0]-1e-6).all()
        for r,c,low in zip(meta.itertuples(),v,floor):
            rows.append([s,i,m,method,seed,r.parent,r.origin,*c,low[0]])
    for m in range(64):
        a,b=observe(tr,m),observe(te,m)
        # Each backward stage is refit on the actual report age at this stage.
        fit,test=backward(a,b,0,1,False)
        costs=[components(a,x,1,1)[:,0].sum() for x in fit]
        j=int(np.argmin(costs))
        v=components(b,test[j],1,1)
        assert np.all(v[:,0]>=floor[:,0]-1e-6)
        schedules.append([s,i,m,1+j/10,*v.sum(0),floor[:,0].sum()])
        if m not in [0,7,28,63]:continue
        record(m,'fitted',0,test[j])
        # 432 simple rules: buy and rental cutoffs and last purchase month.
        grid=list(product(np.arange(12)/10,np.arange(12)/10,[1,2,3]))
        idx=np.argmin([components(a,threshold(a,p),1,1)[:,0].sum() for p in grid])
        tuning.append([s,i,m,1+j/10,*grid[idx]])
        record(m,'rule',0,threshold(b,grid[idx]))
        raw=np.stack([acts[k][:,:,t] for t,k in enumerate(ages(m))],axis=2)
        for seed,x in zip(SEEDS,raw):record(m,'ppo',seed,x)
    return rows,schedules,tuning

def main(verify):
    checks()
    sets=[evaluate(s,i) for s in ['MRI','CT'] for i in range(8)]
    for j,(name,cols) in enumerate([
       ('ledger','service fold mask method seed region period bill rent buy spot overflow floor'),
       ('grid','service fold mask multiplier bill rent buy spot overflow floor'),
       ('fit','service fold mask multiplier buy_cut rent_cut until')]):
        frame=pd.DataFrame([r for result in sets for r in result[j]],columns=cols.split())
        write(frame,'cross_'+name,verify)
        if j==0:
            grouped=frame.groupby(['service','mask','method','seed'])[['bill','rent','buy','spot','overflow','floor']].sum().groupby(level=[0,1,2]).mean()
            print(grouped.round(1).to_string())
            old=pd.read_csv(D/'timing_schedules.csv')
            for (s,m,model),r in grouped.iterrows():
                if model=='ppo':
                    orig=old[(old.service==s)&(old['mask']==m)&(old['mode']=='switch')].iloc[0]
                    np.testing.assert_allclose(r.values[:5],orig[['bill','rental','buys','spot','overflow']].to_numpy(float),rtol=1e-8)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)

