"""Before commitments: robust, integer, two-stage investment under a common first-wave shock
within each division. Symmetric first wave per division. Event observed after six months.
A national facility can allocate final sites across dates in single-site units.
Static has no observation but can start follow-on sites before month six.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
from scipy.optimize import milp,LinearConstraint,Bounds
from math import comb
from network_budget import D,save,stream
import numpy as np,pandas as pd
from functools import lru_cache

@lru_cache(None)
def basis(aligned,ramp,capex):
    months=144 if aligned else 120
    grid=np.stack([[stream(t,late,months=months,equal_life=aligned,delay=ramp)-(np.arange(months+1)==t)*(capex-4)
             for t in range(25)] for late in [0,1]])
    return grid.cumsum(2),grid@(1.12**(-np.arange(months+1)/12))

def solve(n,limit,aligned,ramp,capex,start,k,month):
    cum,pv=basis(aligned,ramp,capex)
    expected=.8*pv[0]+.2*pv[1]
    if k is None: # fixed, at least one site per division at month 0
        init=start*n*cum[:,0].min(0)
        v=start*n*expected[0]
    else: # k of n divisions are late
        init=start*((n-k)*cum[0,0]+k*cum[1,0])
        v=start*((n-k)*pv[0,0]+k*pv[1,0])
    m=n*(25-start)
    if m==0:
        if -init.min()>limit*n+1e-8:return None
        return v,-init.min(),'-',0.
    cost=-cum[:,month:].min(0).T
    A=np.vstack([cost,np.ones(cost.shape[1])])
    r=milp(-expected[month:],integrality=np.ones(A.shape[1]),bounds=Bounds(0,m),
       constraints=LinearConstraint(A,np.r_[np.full(len(init),-np.inf),m],np.r_[limit*n+init,m]),
       options={'mip_rel_gap':0.0})
    if r.status==2:return None
    assert r.success,r.message
    x=r.x.round().astype(int);peak=(cost@x-init).max()
    assert x.sum()==m and peak<=limit*n+1e-6
    np.testing.assert_allclose(expected[month:]@x,-r.fun,atol=1e-6)
    return v-r.fun,peak,';'.join(f'{j+month}:{i}' for j,i in enumerate(x) if i),x@np.arange(month,25)
def run(verify):
    rows=[];plans=[]
    scenarios=[('base',6,4),('delay12',12,4),('overrun5',6,4.2)]
    old=pd.read_csv('results/scarcity/activation/lot_size.csv')
    for case,ramp,capex in scenarios:
        for aligned in [True,False]:
            for limit in ([107,108,109,110,111,112,113] if case=='base' else [109,110]):
                for policy,n,month in [('fixed_local',1,0),('fixed_shared',4,0),('ring',1,6),('pool',4,6),('late_report',4,9)]:
                    args=(n,limit,aligned,ramp,capex)
                    options={}
                    if month==0:
                        a=solve(*args,1,None,0)
                        if a:
                            if case=='base' and n==1:
                                prior=old.query('equal_life==@aligned and funding==@limit and lot==1').iloc[0]
                                np.testing.assert_allclose(a[0],prior.npv,atol=1e-6)
                            initial=1+sum(int(v.split(':')[1]) for v in a[2].split(';') if v.startswith('0:'))
                            options[initial]=[a[0]*4/n,a[3]*4/n,[a]]
                    else:
                        for start in range(1,26):
                            bad=solve(*args,start,n,month)
                            if bad is None:continue
                            schedule=[solve(*args,start,k,month) for k in range(n)]+[bad]
                            if not all(schedule):continue
                            q=np.array([comb(n,k)*.2**k*.8**(n-k) for k in range(n+1)])
                            v,h=[q@np.array([s[j] for s in schedule])*4/n for j in (0,3)]
                            options[start]=[v,h,schedule]
                    if not options:continue
                    best=max(options,key=lambda j:options[j][0]);v,h,ss=options[best]
                    rows.append([case,int(aligned),limit*4,policy,best*4/n if not month else best*4,v,h,max(a[1] for a in ss)*4/n])
                    for k,a in enumerate(ss):
                        plans.append([case,int(aligned),limit*4,policy,best,k if month else -1,*a])
                print(case,aligned,limit,flush=True)
    out=pd.DataFrame(rows,columns='case aligned cap policy launches npv deferral_site_months worst'.split())
    save(out,'replan',verify)
    save(pd.DataFrame(plans,columns='case aligned cap policy initial_per_unit delays value peak follow_on deferral'.split()),'states',verify)
    print(out.query('aligned==1 and cap in [436,440]').round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');run(p.parse_args().verify)