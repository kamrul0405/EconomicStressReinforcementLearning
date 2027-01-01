"""Frozen staffing-report rules under transient staffing: see staffing_path_plan.md."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from staff_value import CAL,TEST,QUOTES,OLD,NEW,branches,measure,probs,OUT as ORIGINAL
from access_floor import accounting,T,C,N,H
from audit_information import setup,D
OUT=D/'staffing_path'
PATHS=['permanent','half_retained','annual_reset','opposite_after_one']
DLEVELS=sorted({d for d,e in TEST})
ARMS={'neither':(False,None),'occupancy':(True,None),'staff80':(False,.8),'both80':(True,.8)}
def mixing(path,i,t):
    if path=='opposite_after_one':
        weights=np.eye(4)[i if t==0 else 3-i]
    else:
        p={'permanent':1.,'half_retained':.5,'annual_reset':0.}[path]
        weights=(p**t)*np.eye(4)[i]+(1-p**t)*np.ones(4)/4
    assert np.isclose(weights.sum(),1.)
    return weights

def markets(dep,extra,build,path):
    # Exact marginal staffing distribution at each year. Staffing path is
    # exogenous; state occupancy and actions do not depend on its evolution.
    E=[accounting(setup('US',d,extra,build)) for d in DLEVELS]
    i=DLEVELS.index(dep)
    cash=np.zeros_like(E[0][0]);context=E[0][1]['context'].copy()*0
    demand=E[0][2]
    for t in range(H):
        w=mixing(path,i,t)
        # Restrict accounting columns to this decision year; no need to expand
        # the Markov policy state as neither trained actor observes new staff.
        step=T==t
        cash[step]=w@np.array([v[0][step] for v in E])
        context=context+sum(a*v[1]['context'].multiply(step) for a,v in zip(w,E) if a)
    return cash,context.tocsr(),demand

def score(env,flows):
    v,s,d=env
    return (np.stack([np.bincount(C,weights=v*x,minlength=N) for x in flows]),
            np.stack([s@x for x in flows]),(d@flows[0]))

def rules(f,seed,b,fl,arm):
    occ,rel=ARMS[arm]
    labels,_=probs(.13,occ,rel)
    r=f[(f.seed==str(seed))&(f.build==b)&(f.floor==fl)&(f.arm==arm)]
    ix=r.set_index(['occupancy','staff','rho'])
    x=np.array([[ix.loc[(*l,k),'branch'] for k in range(3)]for l in labels],int)
    assert len(r)==x.size
    return x

def main(verify):
    file=pd.read_csv(ORIGINAL/'ablation_rules.csv',dtype={'seed':str})
    rows=[]
    for path in PATHS:
        # All four processes keep each year's unconditional distribution fixed.
        for t in range(H):
            matrix=np.array([mixing(path,i,t) for i in range(4)])
            np.testing.assert_allclose(matrix.sum(0),1.)
            np.testing.assert_allclose(matrix.sum(1),1.)
        for b in QUOTES:
            env={(dep,extra):markets(dep,extra,b,path) for dep,extra in TEST}
            for seed in OLD+NEW+['DP']:
                flows=branches(seed,b)
                res={k:score(e,flows) for k,e in env.items()}
                for fl in ['delayed','none','blind']:
                    base=rules(file,seed,b,fl,'neither')
                    for arm,(occ,rel) in ARMS.items():
                        choice=rules(file,seed,b,fl,arm)
                        for d,e in TEST:
                            m=measure(res[d,e],d,occ,rel,choice,rel,base)
                            rows.append(dict(path=path,seed=str(seed),floor=fl,build=b,arm=arm,deploy=d,extra=e,**m))
    detail=pd.DataFrame(rows)
    key=['seed','floor','build','arm','deploy','extra']
    x=detail[detail.path=='permanent'].set_index(key).sort_index()
    ref=pd.read_csv(ORIGINAL/'ablation.csv',dtype={'seed':str})
    y=ref[ref['sample']=='test'].set_index(key).sort_index()
    assert x.index.equals(y.index)
    for col in ['npv','gain','service','context_losses','label_losses','blind_context_losses','blind_minimum_pp','blind_label_losses']:
        np.testing.assert_allclose(x[col],y[col],atol=1e-8,rtol=1e-9)
    key=['path','seed','floor','build','deploy','extra']
    base=detail[detail.arm=='neither'].set_index(key)[['npv','service']]
    assert not base.index.has_duplicates
    detail=detail.join(base,on=key,rsuffix='_blind')
    detail['increment']=detail.npv-detail.npv_blind
    detail['algorithm']=np.where(detail.seed=='DP','DP','PPO')
    out=[]
    for (path,alg,floor),d in detail.groupby(['path','algorithm','floor']):
        pivot=d.pivot(index=key,columns='arm',values='increment')
        delta=pivot.both80-pivot.occupancy-pivot.staff80
        means=pivot.groupby(['build','deploy','extra']).mean()
        both=d[d.arm=='both80']
        assert len(means)==36
        out.append([path,alg,floor,len(pivot),pivot.occupancy.mean(),pivot.staff80.mean(),pivot.both80.mean(),
                    delta.mean(),int((means.both80>1e-9).sum()),int((both.blind_context_losses>0).sum()),
                    int((both.blind_label_losses>0).sum()),both.blind_minimum_pp.min(),100*both.service.mean()])
    summary=pd.DataFrame(out,columns='path algorithm floor count occupation staff joint interaction positive_settings context_failed label_failed worst_pp service'.split())
    if not verify:OUT.mkdir(exist_ok=True)
    for n,d in [('scores',summary),('detail',detail)]:
        p=OUT/(n+'.csv')
        if verify:pd.testing.assert_frame_equal(d,pd.read_csv(p,dtype={'seed':str}),check_dtype=False,rtol=1e-9,atol=1e-9)
        else:d.to_csv(p,index=False,float_format='%.13g')
    print(summary.round(6).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)

