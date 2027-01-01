"""Frozen activation policy replay on eight DM01 services, including a delayed-ledger check."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from scarcity_env import *
from scarcity_eval import naive
from contract_eval import MODES,rules
import argparse
D=O/('activation_taper' if __import__('os').environ.get('PPO_TAPER')=='1' else 'activation')

def save(name,z,verify):
    path=D/(name+'.csv')
    if verify:pd.testing.assert_frame_equal(z.reset_index(drop=True),pd.read_csv(path),check_dtype=False,atol=1e-6,rtol=1e-8)
    else:z.to_csv(path,index=False,float_format='%.12g')

def ledger(e,raw,lag,credit,cap):
    act=actions(raw);t=np.arange(6)
    first=np.where(act==2,t,7).min(1)
    signed=first<6
    live=(t[None]>=first[:,None]+lag)
    protected=live|(act==1)
    fee=.6*(act==1).sum(1)+signed*(2.4-credit*.4*np.minimum(lag,6-first))
    need=e['w'][:,None]*np.maximum(0,e['d']-protected)
    pool=np.zeros((len(e['tot']),6))
    np.add.at(pool,e['id'],need)
    high=np.maximum(pool-cap*e['tot'][:,None],0)
    payment=np.bincount(e['id'],weights=e['w']*fee)+pool.sum(1)+high.sum(1)
    return payment,high.sum(1),np.bincount(e['id'],weights=e['w']*signed)

def check(e,raw,lag,credit,cap,paid):
    ids=e['id']==0
    costs=0.; w=e['w'][ids]
    # Independent state machine for the first group of every replay.
    active=np.full(len(w),9)
    for t in range(6):
        action=raw[ids,t]
        buy=(active==9)&(action==2)
        rent=(active==9)&(action==1)
        active[buy]=t+lag
        costs+=w@(buy*(2.4-credit*.4*min(lag,6-t))+.6*rent)
        r=w@np.maximum(0,e['d'][ids,t]-((active<=t)|rent))
        costs+=r+max(0,r-w.sum()*cap)
    np.testing.assert_allclose(costs,paid[0],atol=1e-7)
    if not lag:np.testing.assert_allclose(paid,cost(e,raw,cap)[0],atol=1e-7)

def best(e):
    out={}
    a=[naive(e,*r) for r in rules]
    for lag in range(3):
        for cr in [0,1]:
            for cap in CAP:
                costs=[ledger(e,raw,lag,cr,cap)[0].sum() for raw in a]
                out[lag,cr,cap]=rules[np.argmin(costs)]
    return out

def main(verify):
    tuned=best(cohort(fit=True))
    save('thresholds',pd.DataFrame([[*key,*v] for key,v in tuned.items()],columns=['lag','credit','cap','buy','rent']),verify)
    W=dict(np.load(D/'ppo_3600.npz'))
    old=dict(np.load(O/'anneal/ppo_3600.npz'))
    actor=lambda z,i:{k:z[k][i] for k in ('W','b','A','c')}
    rows=[];points=[];groups=[]
    for name in MODES:
        e=cohort(name)
        meta=e['meta'].groupby(['origin','parent'],sort=False).size().reset_index(name='sites')
        assert np.array_equal(e['id'],e['meta'].groupby(['origin','parent'],sort=False).ngroup())
        load=(e['w'][:,None]*e['d']).sum()
        shape=e['d'].shape
        for (lag,cr,cap),cuts in tuned.items():
            plans=[(label,0,np.full(shape,i)) for i,label in enumerate(['wait','rent','buy'])]
            plans.append(('threshold',0,naive(e,*cuts)))
            for i,s in enumerate(SEEDS):
                plans.append(('prior',s,policy(e,cap,actor(old,12+i))))
                for j,label in enumerate(['instant','blind','aware']):
                    context=[2*(cap-1),lag-1 if j==2 else 0,2*cr-1 if j==2 else 0]
                    h=dict(e)
                    h['x']=np.concatenate([e['x'],np.broadcast_to(context[:2],(*shape,2))],axis=2)
                    a=policy(h,1+context[-1]/2,actor(W,6*j+i))
                    plans.append((label,s,a))
            for label,s,raw in plans:
                paid,emergency,purchased=ledger(e,raw,lag,cr,cap)
                check(e,raw,lag,cr,cap,paid)
                rows.append([name,len(raw),lag,cr,cap,label,s,paid.sum(),100*emergency.sum()/load,100*purchased.sum()/e['w'].sum()])
                if lag==1 and not cr:
                    groups.extend([[name,par,label,s,v] for par,v in zip(meta.parent,paid)])
    results=pd.DataFrame(rows,columns='test windows lag credit cap policy seed cost emergency_pct purchased_pct'.split())
    save('replay',results,verify)
    g=pd.DataFrame(groups,columns='test parent policy seed cost'.split()).groupby(['test','parent','policy','seed']).cost.sum()
    z=results.groupby(['test','lag','credit','policy','seed'],as_index=False)[['cost','emergency_pct','purchased_pct']].mean()
    for (name,lag,cr),case in z.groupby(['test','lag','credit']):
        informed=case[case.policy=='aware']
        for label,t in case.groupby('policy'):
            lo=hi=np.nan
            if lag==1 and cr==0:
                def matrix(policy):
                    x=g.loc[name].xs(policy,level='policy').unstack().to_numpy()
                    return np.broadcast_to(x,(len(x),6))
                a=matrix('aware');b=matrix(label)
                rng=np.random.default_rng(428)
                p=len(a)
                u=rng.multinomial(p,np.ones(p)/p,5000)
                v=rng.multinomial(6,np.ones(6)/6,5000)
                draw=lambda x:((u@x)*v).sum(1)
                lo,hi=np.quantile(100*(1-draw(a)/draw(b)),[.025,.975])
                np.testing.assert_allclose(a.mean()/b.mean(),informed.cost.mean()/t.cost.mean())
            points.append([name,lag,cr,label,100*(1-informed.cost.mean()/t.cost.mean()),lo,hi,
                           int((informed.cost.to_numpy()<t.cost.to_numpy()-1e-7).sum()),t.emergency_pct.mean(),t.purchased_pct.mean()])
    comp=pd.DataFrame(points,columns='test lag credit comparison saving_pct lo hi wins emergency_pct purchased_pct'.split())
    save('comparison',comp,verify)
    print(comp.query("lag==1 and credit==0 and comparison in ['instant','threshold','blind']").round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
