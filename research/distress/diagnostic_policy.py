"""Six-step offline fitted action values on exogenous, observed DM01 volume paths."""
import argparse,hashlib,itertools
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path('results/diagnostics')
BASE=(.1,.6,2.4)
H=6
MONTHS=pd.period_range('2021-04','2026-10',freq='M')
RULES=['queue','use','joint','no_rent','no_buy','simple','constant','wait','buy','rent','oracle']

def episodes():
    panel=pd.read_csv(OUT/'panel.csv')
    assert not panel.duplicated(['provider','test','month']).any()
    w=panel.pivot(index=['provider','test'],columns='month',values=['activity','queue'])
    meta=[]; aa=[]; qq=[]; audit=[]
    for j in range(13,62,H):
        months=MONTHS[j-12:j+H].astype(str)
        a,q=[w[k][months].to_numpy() for k in ['activity','queue']]
        ok=np.isfinite(a+q).all(1)&(a>0).all(1)&(a[:,:9].mean(1)>=100)
        m=w.index.to_frame(index=False)
        m['origin']=str(MONTHS[j])
        m['reserved']=[hashlib.sha256(x.encode()).digest()[0]%3==0 for x in m.provider]
        for t in ['MRI','CT']:
            z=m.test==t
            audit.append([str(MONTHS[j]),t,z.sum(),sum(ok&z)])
        meta.append(m[ok]); aa.append(a[ok]); qq.append(q[ok])
    m=pd.concat(meta,ignore_index=True)
    train=(m.origin<'2025-05') & (m.test=='MRI') & ~m.reserved
    test=m.origin>='2025-05'
    assert not set(m.provider[train])&set(m.provider[test&m.reserved])
    assert str(pd.Period(m.origin[train].max())+5)<m.origin[test].min()
    return m,np.vstack(aa),np.vstack(qq),train.to_numpy(),test.to_numpy(),pd.DataFrame(audit,columns=['origin','test','codes_in_panel','eligible'])

def features(a,q,block,lag=0):
    b=a[:,:9].mean(1,keepdims=True)
    demand=np.maximum(0,(a/b-1)/block)
    used=np.minimum(demand,1)
    u=np.stack([used[:,9+t-lag:12+t-lag].mean(1) for t in range(H)],axis=1)
    z=q[:,11-lag:17-lag]/b
    return demand[:,12:],u,z

def estimate(x,states,train,rent,buy):
    # Overflow is action independent. Owned assets have zero remaining first-block cost.
    # Each fitted conditional mean shrinks toward the stage mean by ten examples.
    v=np.zeros(train.sum()); pi=np.zeros_like(states,dtype=int)
    for t in reversed(range(H)):
        target=np.stack([x[train,t]+v,rent+v,np.full_like(v,buy)],axis=1)
        s=states[train,t]
        count=np.bincount(s,minlength=16)
        sums=np.zeros((16,3)); np.add.at(sums,s,target)
        q=(sums+10*target.mean(0))/(count[:,None]+10)
        pi[:,t]=q.argmin(1)[states[:,t]]
        v=q.min(1)[s]
    return pi

def replay(action,x,rent,buy):
    owned=np.cumsum(action==2,axis=1)-(action==2)>0
    actions=np.where(owned,3,action)
    cost=np.where(actions==0,x,np.choose(actions,[0,rent,buy,0]))
    return cost.sum(1),actions

def run(sample,block,rent,buy,lag=0):
    meta,a,q,tr,te,_=sample
    demand,use,queue=features(a,q,block,lag)
    x=demand.clip(max=1); overflow=(demand-x).sum(1)
    # Same state resolution, edges fitted only on early MRI.
    u,z=[np.searchsorted(np.quantile(y[tr],[.25,.5,.75]),y,side='right') for y in (use,queue)]
    val=meta.copy()
    val['load']=demand.sum(1);val['overflow']=overflow
    val['use_start']=use[:,0];val['queue_start']=queue[:,0]
    for name,state,r,b in [('queue',z,rent,buy),('use',u,rent,buy),('joint',4*z+u,rent,buy),
                            ('no_rent',u,99,buy),('no_buy',u,rent,99)]:
        cost,act=replay(estimate(x,state,tr,r,b),x,r,b)
        val[name]=cost+overflow
        if name=='use':
            val['actions']=[''.join('WRBO'[i] for i in row) for row in act]
            val['spot_use']=overflow+((act==0)*x).sum(1)
            np.testing.assert_allclose(val.spot_use+((act!=0)*x).sum(1),val.load)
    val['simple']=replay(np.where(use*np.arange(H,0,-1)>buy,2,0),x,rent,buy)[0]+overflow
    val['wait']=x.sum(1)+overflow;val['rent']=H*rent+overflow;val['buy']=buy+overflow
    val['constant']=val[val.loc[tr,['wait','rent','buy']].mean().idxmin()]
    # The cheapest path with foresight rents or uses spot until a single purchase.
    path=np.cumsum(np.minimum(x,rent),axis=1)
    val['oracle']=overflow+np.minimum(buy,path[:,-1])
    # With constant price, a known eventual purchase is cheapest immediately.
    np.testing.assert_allclose(val.oracle,overflow+np.min(np.c_[path[:,-1],buy+np.c_[np.zeros(len(x)),path[:,:-1]]],axis=1))
    assert (val[RULES].sub(val.oracle,axis=0)>=-1e-10).all().all()
    return val[te].copy()

def paired(d,other):
    # Resample codes jointly across their later windows.
    z=d.assign(diff=d[other]-d.use).groupby('provider')['diff'].agg(['sum','size']).to_numpy()
    draws=np.random.default_rng(1127).integers(0,len(z),(5000,len(z)))
    num,den=z[draws].sum(1).T
    return np.quantile(num/den,[.025,.975])

def main(verify):
    sample=episodes()
    m,a,q,tr,te,audit=sample
    print('Train MRI',tr.sum(),m[tr].provider.nunique(),'codes')
    rows=[]; sensitivity=[]; windows=[]
    for terms in itertools.product([.05,.1,.2],[.45,.6,.75],[1.8,2.4,3.0]):
        v=run(sample,*terms)
        for mode,g in v.groupby('test'):
            sensitivity.append([*terms,mode,*g[RULES].mean()])
        if terms==BASE: main_table=v
    delayed=run(sample,*BASE,lag=2)
    for (mode,scope),g in [((k,s),v if s=='all' else v[v.reserved]) for k,v in main_table.groupby('test') for s in ['all','reserved']]:
        for rule in RULES:
            rows.append([mode,scope,rule,len(g),g.provider.nunique(),g[rule].mean(),g[rule].mean()-g.use.mean(),
                         *paired(g,rule),100*(1-g.use.sum()/g[rule].sum()),
                         (g.use<g[rule]-1e-9).sum(),(g.use>g[rule]+1e-9).sum()])
        for origin,z in g.groupby('origin'):
            windows.append([mode,scope,origin,len(z),*z[RULES].mean()])
    summary=pd.DataFrame(rows,columns='test scope rule windows providers mean_cost saving lo hi pct wins losses'.split())
    sens=pd.DataFrame(sensitivity,columns=['block','rent_price','purchase','test',*RULES])
    tables={'episodes':main_table,'summary':summary,'eligibility':audit,'sensitivity':sens,
            'periods':pd.DataFrame(windows,columns=['test','scope','origin','windows',*RULES]),
            'two_month_delay':delayed.groupby('test')[RULES].mean().reset_index()}
    for name,d in tables.items():
        file=OUT/(name+'.csv')
        if verify: pd.testing.assert_frame_equal(d.reset_index(drop=True),pd.read_csv(file),atol=1e-10,rtol=1e-10)
        else: d.to_csv(file,index=False,float_format='%.12g')
    print(summary.query("scope=='all' or rule=='queue'").round(4).to_string(index=False))
    print(sens.assign(win=sens.use<sens.queue-1e-9).groupby('test').win.sum())
    print(tables['two_month_delay'].round(3))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
