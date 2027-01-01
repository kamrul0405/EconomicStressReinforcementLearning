"""Isolate early disclosure when both occupancy values are guaranteed by decision two."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from audit_information import setup, solve, nextk, ok, P, g, D
from audit_ppo import seeds, mapping
OUT=D/'advance'
def map_first(site):
    # True occupancy determines the simulation, but only the signalled site enters
    # the actor and critic at t=0. From t=1 the full state is available.
    idx=np.arange(6*12*6*3)
    first=np.arange(12*6*3)
    idx[first]=mapping(site)[first]
    assert np.unique(idx[first]).size==108
    assert np.array_equal(idx[idx],idx)
    return idx
def fit():
    import closure_ppo_gpu as algo
    dev=algo.Device()
    print(dev.dev.name,flush=True)
    for seed in seeds:
        for site in ('A','B'):
            f=OUT/f'early_{site}_{seed}.npz'
            if f.exists():raise FileExistsError(f)
            z,v,p,h=algo.train(seed,False,dev,map_first(site))
            np.savez_compressed(f,logits=z,critic=v,policy=p,history=h)
            print(site,seed,h[-1],flush=True)

def evaluate(pol):
    cash,served,_,_,fees,demand=setup('US',.1,.34,.08)
    rows=[]
    for k in range(12):
        profile,rho=divmod(k,3)
        a=np.arange(6)[:,None]
        table=np.zeros((6,3,3))
        for t in range(5,-1,-1):
            u=pol[t,k]
            assert ok[a,u].all()
            nxt=table[nextk[a,u]].copy()
            nxt[:,:,:,0]+=cash[profile,a,u]
            nxt[:,:,:,1]+=served[profile,a,u]
            nxt[:,:,:,2]+=demand
            table=g*np.einsum('rs,arsl->arl',P[rho],nxt)
            table[:,:,0]-=fees[u]
        rows.append([k,int(pol[0,k,0,2]),*table[0,2]])
    return rows

def main(verify):
    def save(name,x):
        f=OUT/(name+'.csv')
        if verify:pd.testing.assert_frame_equal(x,pd.read_csv(f),rtol=1e-8,atol=1e-10,check_dtype=False)
        else:x.to_csv(f,index=False,float_format='%.13g')
    z=pd.read_csv(D/'audit_value/timing.csv').query("feedback=='reveal'")
    grouped=z.groupby(['market','deploy','extra','build'])[['history','A','B','full']].mean().reset_index()
    grouped['available']=grouped.full-grouped.history
    for site in ['A','B']:
        inc=grouped[site]-grouped.history
        assert (inc>=-1e-9).all() and (inc<=grouped.available+1e-9).all()
        grouped['fraction_'+site]=inc/grouped.available.where(grouped.available>1e-9)
    save('exact',grouped)
    base=grouped.query("deploy==0.1 & extra==.34 & build==.08")
    print(base.to_string(index=False))
    for k,d in grouped.groupby('market'):
        h=d.B-d.A
        print(k,'win tie loss',sum(h>1e-9),sum(abs(h)<=1e-9),sum(h< -1e-9),'nonzero gap',d.fraction_B.count())
    records=[]
    full=pd.read_csv(D/'closure_ppo_results.csv').query("policy=='PPO full'")
    for seed in seeds:
        for site in ['A','B','late','full']:
            if site=='full':
                path=D/f'closure_ppo_{seed}_0.npz';idx=np.arange(1296)
            elif site=='late':
                path=D/'audit_value'/f'late_{seed}.npz';idx=mapping('late')
            else:path=OUT/f'early_{site}_{seed}.npz';idx=map_first(site)
            z=np.load(path)
            policy=z['policy']
            np.testing.assert_array_equal(policy.ravel(),policy.ravel()[idx])
            masked=np.where(ok[(idx//3)%6],z['logits'][idx],-np.inf)
            np.testing.assert_array_equal(policy.ravel(),masked.argmax(1))
            out=evaluate(policy)
            if site=='full':
                np.testing.assert_allclose(np.array(out)[:,2],full[full.seed==seed].sort_values('context').npv,atol=1e-9)
            assert z['history'][-1,1]==7854210
            np.testing.assert_allclose(np.mean(np.array(out)[:,2]),z['history'][-1,2],atol=1e-9)
            records.extend([[seed,site,*r] for r in out])
    q=pd.DataFrame(records,columns='seed arm context first_action npv served demand'.split())
    save('replay',q)
    m=q.groupby(['seed','arm']).npv.mean().unstack()
    print(m.to_string(),m.mean(),(m.B-m.late).to_list())
    oracle=base[base.market=='US'].iloc[0]
    for key in m.columns:
        assert m[key].max()<=oracle['history' if key=='late' else key]+1e-8
    print('Pooled service',q.groupby('arm').served.sum()/q.groupby('arm').demand.sum())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.train:fit()
    main(a.verify)
