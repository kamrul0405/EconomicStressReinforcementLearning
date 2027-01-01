"""Exact decision-level evaluation of frozen PPO menus. See DECISION_FILTER.md."""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
import severity_eval as se
from route_signal import m, ru, eu, ANCHORS, TEST_ROUTES

OUT = Path("results/decision_filter")
S = [*se.p.SEEDS, se.SEED, "DP"]
K, B, J = m.K, len(ANCHORS), len(ANCHORS)+1
ECON = list(itertools.product([.0625,.125,.175],[.27,.375,.48],[.055,.09,.135]))
ROUTES = np.array([round(b+d,2) for b in ANCHORS for d in (-.07,.07)])
assert not set(ECON).intersection(eu.TRAIN+eu.TEST)
assert np.min(abs(ROUTES[:,None]-np.r_[ANCHORS,TEST_ROUTES])) > .001

def channels():
    eye = np.eye(B)
    local = np.array([se.rs.signal_weights(x)[2] for x in ANCHORS])
    far = np.abs(np.arange(B)[:,None]-np.arange(B))
    far = (far==far.max(axis=1,keepdims=True)).astype(float)
    far /= far.sum(1,keepdims=True)
    d = dict(adjacent=(eye+local)/2, diffuse=(eye+(1-eye)/(B-1))/2,
             distant=(eye+far)/2, random=np.ones((B,B))/B)
    for key,c in d.items():
        np.testing.assert_allclose(c.sum(1),1)
        np.testing.assert_allclose(c.diagonal(),.2 if key=='random' else .5)
    return d

def visits(pol):
    """Expected discounted state-action-successor counts and up-front spend counts."""
    n=len(pol)
    w=np.zeros((K,n,m.A,m.R,m.U,m.R))
    fees=np.zeros((K,n,m.U))
    demand=np.zeros(K)
    for k in range(K):
        z=np.zeros((n,m.A,m.R))
        z[:,m.EMPTY,2]=1
        for t in range(m.H):
            u=pol[:,t,k]
            assert m.MASK[np.arange(m.A)[None,:,None],u].all()
            f=z[...,None]*m.P[k%3]
            one=np.eye(m.U)[u]
            w[k]+=m.gamma**(t+1)*one[...,None]*f[...,None,:]
            fees[k]+=m.gamma**t*(one*z[...,None]).sum((1,2))
            demand[k]+=m.gamma**(t+1)*(f[0]*m.shock).sum()
            z=np.einsum('nars,narb->nbs',f,np.eye(m.A)[m.NEXT[np.arange(m.A)[None,:,None],u]])
            np.testing.assert_allclose(z.sum((1,2)),1)
    return w.reshape(K,n,-1),fees,demand

def values(pol,shares,params):
    w,fees,demand=visits(pol)
    tabs=[ru.tables(*e,s) for s in shares for e in params]
    x,served,_,_,costs=map(np.array,zip(*tabs))
    def score(y):
        return np.stack([y[:,k//3].reshape(len(y),-1) @ w[k].T for k in range(K)],axis=1)
    v=score(x)-np.einsum('hu,knu->hkn',costs,fees)
    service=score(served)/demand[None,:,None]
    assert service.min()>=0 and service.max()<1+1e-10
    for h in (0,-1):
        for k in (0,K-1):
            ref=ru.evaluate_many(tabs[h],k,pol)
            np.testing.assert_allclose(ref[:,0],v[h,k],atol=1e-11)
            np.testing.assert_allclose(ref[:,1]/ref[:,4],service[h,k],atol=1e-11)
    return np.stack([v,service],-1).reshape(len(shares),len(params),K,len(S),J,2)

def select(train):
    # Axes: true bin, context, seed, candidate. One blind option per context and seed.
    v=train[...,0].mean(axis=1)
    blind=np.argmax(v.mean(axis=0),axis=-1)
    blind=np.broadcast_to(blind,(B,K,len(S)))
    follow=np.broadcast_to(np.arange(1,J)[:,None,None],blind.shape)
    gains=[]
    for name in ('adjacent','diffuse'):
        c=channels()[name]
        posterior=c/c.sum(axis=0)
        score=np.einsum('ij,iksp->jksp',posterior,v)
        gains.append(score-np.take_along_axis(score,blind[...,None],axis=-1))
    worst=np.minimum(*gains)
    assert worst.max(axis=-1).min()>=-1e-12
    gate=np.take_along_axis(worst,follow[...,None],axis=-1)[...,0]>1e-12
    best=np.where(worst.max(axis=-1)>1e-12,worst.argmax(axis=-1),blind)
    return dict(hidden=np.zeros_like(blind),follow=follow,blind=blind,
                binary=np.where(gate,follow,blind),filter=best)

def evaluate(grid,scale,menu):
    rows=[]; byseed=[]; cases=[]
    bins=abs(ROUTES[:,None]-ANCHORS).argmin(axis=1)
    assert np.all(np.bincount(bins)==2)
    for law,c in channels().items():
        def score(choice):
            result=np.zeros(grid.shape[:4]+(2,))
            for report in range(B):
                pick=choice[report][None,None,:,:,None,None]
                result+=c[bins,report,None,None,None,None]*np.take_along_axis(grid,pick,axis=4)[...,0,:]
            return result
        ref=score(menu['blind'])
        for name,choice in menu.items():
            y=score(choice)
            delta=y-ref
            for group,sl in [('PPO',slice(None,-1)),('DP',slice(-1,None))]:
                a=y[:,:,:,sl,:]; d=delta[:,:,:,sl,:]
                scenario=d.mean(axis=3)
                x=scenario[...,0]
                freq=(c.mean(0) @ (choice[:,:,sl]!=menu['blind'][:,:,sl]).mean(axis=(1,2)))
                rows.append([scale,law,group,name,a[...,0].mean(),x.mean(),freq,
                             int((x>1e-10).sum()),int((x< -1e-10).sum()),x.size,
                             np.quantile(x,.05),x.min(),100*a[...,1].mean(),100*scenario[...,1].mean(),
                             int((d[...,0].mean((0,1,2))>1e-10).sum())])
                if name=='filter' and group=='PPO':
                    for (i,j,k),dv in np.ndenumerate(x):
                        cases.append([scale,law,ROUTES[i],*ECON[j],k,dv,100*scenario[i,j,k,1]])
            for n,seed in enumerate(S):
                byseed.append([scale,law,seed,name,y[:,:,:,n,0].mean(),delta[:,:,:,n,0].mean()])
    return rows,byseed,cases

def main(verify):
    def menu(s):
        z=se.load(s)
        return [z[0],*z[-B:]]
    pol=np.stack([p for s in S for p in menu(s)])
    choices=select(values(pol,ANCHORS,eu.TRAIN))
    original=m.profiles,m.shock
    nhs=json.loads(Path('results/nhs_calibration.json').read_text())
    rows=[]; seeds=[]; cases=[]
    try:
        for scale in ('US','NHS'):
            if scale=='NHS':
                m.profiles=np.array(list(itertools.product(nhs['occ'],repeat=2)))
                m.shock=np.array(nhs['shock'])
            r,b,z=evaluate(values(pol,ROUTES,ECON),scale,choices)
            rows.extend(r); seeds.extend(b); cases.extend(z)
    finally:
        m.profiles,m.shock=original
    summary=pd.DataFrame(rows,columns='scale channel learner rule npv gain_vs_blind switch_share better worse total p05 minimum service_pct service_delta_pp positive_seeds'.split())
    frames={'summary':summary,
            'seeds':pd.DataFrame(seeds,columns='scale channel seed rule npv gain_vs_blind'.split()),
            'cases':pd.DataFrame(cases,columns='scale channel route deployment overtime capex context gain_vs_blind service_delta_pp'.split()),
            'menu':pd.DataFrame([[r,k,s,*[int(q[r,k,n]) for q in choices.values()]]
                        for r,k,n in np.ndindex(B,K,len(S)) for s in [S[n]]],
                        columns=['report','context','seed',*choices])}
    OUT.mkdir(exist_ok=True)
    for name,f in frames.items():
        path=OUT/(name+'.csv')
        if verify:
            old=pd.read_csv(path,dtype={'seed':str})
            if 'seed' in f: f['seed']=f.seed.astype(str)
            pd.testing.assert_frame_equal(f,old,atol=1e-10,rtol=1e-10)
        else:
            f.to_csv(path,index=False,float_format='%.13g')
    print(summary[(summary.learner=='PPO') & ((summary.channel.isin(['adjacent','diffuse'])) | (summary.rule=='filter'))].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
