"""Large-network signing problem: state = observed late sites; exact enumeration.
Units are USD millions. All cases are illustrative, not sponsor or issuer data."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from activation_rollout import stream
import math,itertools,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
D=Path('results/network')
def grid(divisions,lot,earliest,aligned,rate=.12,carry=.025,delay=6,conversion=.60,ebitda=2,budget=110,capex=4):
    n=20*divisions
    months=144 if aligned else 120
    curves=np.stack([[stream(t,i,ebitda=ebitda,conversion=conversion,months=months,carry=carry,delay=delay,equal_life=aligned)
                      -(capex-4)*(np.arange(months+1)==t) for t in range(25)] for i in (0,1)])
    pv=curves@((1+rate)**(-np.arange(months+1)/12))
    exp=.8*pv[0]+.2*pv[1]
    # States count observed late sites, no information about remaining orders.
    late=np.arange(n+1)
    first=(n-late[:,None])*curves[0,0]+late[:,None]*curves[1,0]
    plans=np.array(list(itertools.combinations_with_replacement(range(earliest,25),5*divisions//lot)))
    margin=budget*divisions+first.cumsum(1)
    worst=lot*curves.cumsum(2).min(0)[plans].sum(1)
    value=lot*exp[plans].sum(1)
    rows=[]
    static=earliest==0
    for k in ([n] if static else late):
        # For a decision before launches, protect against either end of the
        # affine initial cash path at every date (not just the all-late path).
        room=margin.min(0) if static else margin[k]
        slack=(room+worst).min(1)
        ok=slack>=-1e-8
        if not ok.any():
            rows.append([k,0,'none',np.nan,np.nan,np.nan,np.nan])
            continue
        j=np.where(ok,value,-np.inf).argmax()
        plan=plans[j]
        total=(n-k)*pv[0,0]+k*pv[1,0]+value[j]
        rows.append([k,ok.sum(),':'.join(map(str,plan)),budget*divisions-slack[j],total,plan.mean(),((plan+6)*lot).sum()])
        # Check every endpoint combination for each optimal plan.
        cash=np.array([first[k]+lot*curves[list(path),plan].sum(0) for path in itertools.product([0,1],repeat=len(plan))])
        p=np.array([.2**sum(path)*.8**(len(plan)-sum(path)) for path in itertools.product([0,1],repeat=len(plan))])
        peak=(-cash.cumsum(1)).max()
        if static:peak=max(peak,(-(cash-first[k]+first[0]).cumsum(1)).max())
        np.testing.assert_allclose([peak,p@cash@((1+rate)**(-np.arange(months+1)/12))],rows[-1][3:5],atol=1e-7)
    z=pd.DataFrame(rows,columns='late feasible plan worst_funding npv last_tranche_mean earliest_open_site_sum'.split())
    z['total_plans']=len(plans)
    z['initial_value']=(n-z.late)*pv[0,0]+z.late*pv[1,0]
    z['expected_initial']=n*exp[0]
    z['unconstrained_start_now']=(n+5*divisions)*exp[0]
    return z
def dist(n,size):
    size=min(n,size); assert n%size==0
    return np.arange(0,n+1,size),binom.pmf(np.arange(n//size+1),n//size,.2)
def average(z,n,size):
    k,p=dist(n,size)
    assert np.isclose(k@p,n*.2)
    g=z.loc[k]
    return [g.npv.to_numpy()@p*80/n,g.last_tranche_mean.to_numpy()@p,
            p[g.feasible==0].sum()]
def save(f,name,verify):
    p=D/(name+'.csv')
    if verify:pd.testing.assert_frame_equal(f.reset_index(drop=True),pd.read_csv(p),check_dtype=False,rtol=1e-7,atol=1e-7)
    else:f.to_csv(p,index=False,float_format='%.12g')
def run(verify):
    D.mkdir(exist_ok=True)
    tables=[];rows=[]
    cases={'base':{},'budget109':{'budget':109},'budget111':{'budget':111},'carry0':{'carry':0},'delay12':{'delay':12},
           'return16':{'rate':.16},'cash40':{'conversion':.4},'overrun5':{'capex':4.2},'low':{'ebitda':1},'high':{'ebitda':3}}
    for scenario,kwargs in cases.items():
        for aligned in [True,False]:
            d={}
            for kind,b,lot,t in [('ring',1,5,6),('pool',4,5,6),('block',4,20,6),('lag',4,5,9),('slow',4,5,12),('static',4,5,0)]:
                z=grid(b,lot,t,aligned,**kwargs)
                d[kind]=z
                tables.append(z.assign(scenario=scenario,aligned=int(aligned),policy=kind))
            static=d['static']
            # Fixed means only the final 20 sites are free to move (starts from month zero).
            if static.feasible.iloc[-1]:
                fixed=static.npv.iloc[-1]-static.initial_value.iloc[-1]+static.expected_initial.iloc[0]
            else:fixed=np.nan
            for size in [1,5,20,40,80]:
                a,b,c,h,u=[average(d[x],20 if x=='ring' else 80,size) for x in ['ring','pool','block','lag','slow']]
                assert b[2]<1e-9 or np.isnan(b[0])
                if np.isfinite(a[0]) and np.isfinite(b[0]):assert b[0]>=a[0]-1e-7
                rows.append([scenario,int(aligned),size,static.unconstrained_start_now.iloc[0],fixed,*a,*b,*c,*h,*u,
                             b[0]-fixed,b[0]-a[0],b[0]-c[0],b[0]-h[0],20*(a[1]-b[1])])
    f=pd.DataFrame(rows,columns='scenario aligned shock_size now fixed'.split()+[x+'_'+y for x in ['ring','pool','block','lag','slow'] for y in ['value','month','infeasible']]+
                  'vs_fixed vs_ring vs_block vs_lag site_months'.split())
    save(pd.concat(tables,ignore_index=True),'decisions',verify);save(f,'economics',verify)
    print(f.query('scenario=="base"')[['aligned','shock_size','now','fixed','ring_value','pool_value','ring_month','pool_month','vs_ring','vs_block','vs_lag','site_months']].round(4).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');run(p.parse_args().verify)