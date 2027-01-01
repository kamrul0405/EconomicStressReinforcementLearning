"""Post-result retention curve for the same frozen v27 menus (no selection)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from staffing_path import OUT,DLEVELS,QUOTES,TEST,OLD,NEW,ARMS,ORIGINAL,branches,rules,accounting,setup,T,C,N,H,probs
GRID=np.linspace(0,1,21)
def year_arrays(build,extra,flows):
    val=[];serv=[];loads=[]
    for d in DLEVELS:
        v,s,dem=accounting(setup('US',d,extra,build))
        val.append(np.stack([np.stack([np.bincount(C,weights=v*x*(T==t),minlength=N) for x in flows]) for t in range(H)]))
        serv.append(np.stack([np.stack([s['context']@(x*(T==t)) for x in flows]) for t in range(H)]))
        loads.append(dem@flows[0])
    np.testing.assert_allclose(loads,np.broadcast_to(loads[0],np.shape(loads)))
    return np.array(val),np.array(serv),loads[0]
def eval_grid(cash,service,load,dep,choice,occ,rel,blind,pp):
    # cash,service shape [retention grid,branch,context]
    _,p=probs(dep,occ,rel)
    c=np.arange(N);a=choice[:,c%3]
    values=cash[:,a,c]
    ss=service[:,a,c]
    ref=service[:,0]
    blind=blind[0,c%3]
    delta=(p*ss).sum(1)-ref
    gap=(p*ss).sum(1)-service[:,blind,c]
    v=(p*values).sum((1,2))/N
    svc=(p*ss).sum((1,2))/load.sum()
    return v,svc,(delta/load<-1e-8).any(1),(gap/load<-1e-8).any(1)
def main(verify):
    file=pd.read_csv(ORIGINAL/'ablation_rules.csv',dtype={'seed':str})
    rows=[]
    powers=GRID[:,None]**np.arange(H)
    for b in QUOTES:
        for seed in OLD+NEW+['DP']:
            flows=branches(seed,b)
            for extra in sorted({e for _,e in TEST}):
                x,y,load=year_arrays(b,extra,flows)
                for i,dep in enumerate(DLEVELS):
                    # E[Y_t|initial] = mean_t + p^t(initial_t - mean_t)
                    cash=x.mean(0).sum(0)+np.einsum('pt,tbc->pbc',powers,x[i]-x.mean(0))
                    service=y.mean(0).sum(0)+np.einsum('pt,tbc->pbc',powers,y[i]-y.mean(0))
                    for floor in ['delayed','blind','none']:
                        blind=rules(file,seed,b,floor,'neither')
                        for arm,(occ,rel) in ARMS.items():
                            ch=rules(file,seed,b,floor,arm)
                            v,s,l,g=eval_grid(cash,service,load,dep,ch,occ,rel,blind,powers)
                            for j,p in enumerate(GRID):
                                rows.append([p,str(seed),floor,b,dep,extra,arm,v[j],s[j],l[j],g[j]])
    f=pd.DataFrame(rows,columns='retention seed floor build deploy extra arm npv service loss_delayed loss_blind'.split())
    base=f[f.arm=='neither'].set_index(['retention','seed','floor','build','deploy','extra']).npv
    f=f.join(base,on=base.index.names,rsuffix='_blind')
    f['increment']=f.npv-f.npv_blind
    f['algorithm']=np.where(f.seed=='DP','DP','PPO')
    rows=[]
    for (p,alg,fl),g in f.groupby(['retention','algorithm','floor']):
        v=g.pivot(index=['seed','build','deploy','extra'],columns='arm',values='increment')
        both=g[g.arm=='both80']
        rows.append([p,alg,fl,len(v),v.both80.mean(),(v.both80-v.occupancy-v.staff80).mean(),
                     int((v.groupby(['build','deploy','extra']).both80.mean()>1e-9).sum()),
                     int(both.loss_delayed.sum()),int(both.loss_blind.sum())])
    z=pd.DataFrame(rows,columns='retention algorithm floor count joint interaction positive_settings context_failed_delayed context_failed_blind'.split())
    ref=pd.read_csv(OUT/'scores.csv').set_index(['path','algorithm','floor'])
    for p,name in [(0.,'annual_reset'),(.5,'half_retained'),(1.,'permanent')]:
        a=z[z.retention==p].set_index(['algorithm','floor']).sort_index()
        b=ref.loc[name].sort_index()
        np.testing.assert_allclose(a[['joint','interaction','positive_settings','context_failed_blind']],
                                   b[['joint','interaction','positive_settings','context_failed']],atol=1e-8,rtol=1e-9)
    # With six annual periods, exact mean gross value is polynomial degree <=5.
    # Fit the polynomial to all 21 aggregates and check residual against table.
    cuts=[]
    for key,d in z.groupby(['algorithm','floor']):
        for fee in [0.,.0005]:
            power=np.polynomial.Polynomial.fit(d.retention,d.joint-fee,5).convert()
            np.testing.assert_allclose(power(d.retention),d.joint-fee,atol=1e-11,rtol=0.)
            roots=power.roots()
            roots=sorted(float(r.real) for r in roots if abs(r.imag)<1e-6 and 0<=r.real<=1)
            cuts.append([*key,fee,len(roots),'|'.join(f'{r:.10f}' for r in roots)])
    cuts=pd.DataFrame(cuts,columns='algorithm floor fee crossings roots'.split())
    print(z[(z.algorithm=='PPO')&(z.floor.isin(['blind','delayed']))].round(7).to_string(index=False))
    print(cuts.to_string(index=False))
    for name,data in [('curve',z),('break_even',cuts)]:
        path=OUT/(name+'.csv')
        if verify:
            pd.testing.assert_frame_equal(data,pd.read_csv(path,keep_default_na=False,dtype={'roots':str}),check_dtype=False,atol=1e-10,rtol=1e-9)
        else:data.to_csv(path,index=False,float_format='%.13g')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)

