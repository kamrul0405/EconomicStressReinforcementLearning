"""Replay the archived PPO probability distributions as well as their greedy actions.
No fit, checkpoint selection, or sampled test trajectories. Check aliases, greedy
references and a second forward recursion; score all initial demand indices.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from audit_information import D, H, P, g, rhos, nextk, ok, setup
from audit_ppo import seeds, mapping
from advance_report import map_first

OUT = D / 'stochastic_eval'
ARMS = ['masked', 'late', 'A', 'B', 'full']
S = np.arange(H*12*6*3)
T, K, A, R = np.indices((H,12,6,3))


def actor(arm, seed):
    if arm == 'masked':
        index = (((T*3+K%3)*6+A)*3+R).ravel()
        file = D/f'closure_ppo_{seed}_1.npz'
    elif arm == 'full':
        index = S
        file = D/f'closure_ppo_{seed}_0.npz'
    elif arm == 'late':
        index = mapping('late')
        file = D/'audit_value'/f'late_{seed}.npz'
    else:
        index = map_first(arm)
        file = D/'advance'/f'early_{arm}_{seed}.npz'
    with np.load(file) as z:
        logits = z['logits'][index]
        policy = z['policy']
    valid = np.broadcast_to(ok[None,None,:,None,:], (*T.shape,5))
    pi = softmax(np.where(valid, logits.reshape(valid.shape), -np.inf), axis=-1)
    assert np.isfinite(pi).all() and (pi[~valid]==0.).all()
    np.testing.assert_allclose(pi.sum(-1),1,atol=2e-15,rtol=0)
    np.testing.assert_array_equal(pi.argmax(-1),policy)
    # Each indistinguishable state has one probability vector, not only one
    # greedy action. Remap to compressed actor ids and test all tied rows.
    signature = pi.reshape(-1,5)
    _, first, inverse = np.unique(index,return_index=True,return_inverse=True)
    np.testing.assert_array_equal(signature,signature[first[inverse]])
    return pi, np.eye(5)[policy]


def backward(pi, env):
    cash,service,_,_,fees,demand=env
    immediate = np.stack([cash,service,np.broadcast_to(demand,cash.shape)],-1)
    result = []
    for k in range(12):
        c,j=divmod(k,3)
        v=np.zeros((6,3,3))
        for t in range(H-1,-1,-1):
            follow=v[nextk.clip(min=0)]
            q=g*np.einsum('rs,ausl->arul',P[j],follow+immediate[c])
            q[...,0]-=fees
            v=(q*pi[t,k,...,None]).sum(2)
        result.append(v[0])
    return np.asarray(result)


def forward(pi,env,initial):
    # Independent evaluation: propagate joint asset and load mass from start;
    # costs are paid before transition and service/contribution after.
    cash,service,_,_,fees,demand=env
    out=np.zeros((12,3))
    for k in range(12):
        c,j=divmod(k,3)
        mass=np.zeros((6,3));mass[0,initial]=1
        for t in range(H):
            act=mass[...,None]*pi[t,k]
            f=act[...,None]*P[j][None,:,None,:]
            out[k,0]+=g**(t+1)*np.sum(f*cash[c,:,None,:,:])-g**t*np.sum(act*fees)
            out[k,1]+=g**(t+1)*np.sum(f*service[c,:,None,:,:])
            out[k,2]+=g**(t+1)*np.sum(f*demand)
            moved=f.sum(1)
            mass.fill(0.)
            for a,u in zip(*np.where(ok)):
                mass[nextk[a,u]]+=moved[a,u]
            np.testing.assert_allclose(mass.sum(),1.,atol=2e-14,rtol=0)
    return out


def run():
    env=setup('US',.1,.34,.08)
    refs=pd.read_csv(D/'advance/replay.csv')
    base=pd.read_csv(D/'closure_ppo_results.csv')
    rows=[]
    for seed in seeds:
        for arm in ARMS:
            pi,greedy=actor(arm,seed)
            for tag,actions in [('greedy',greedy),('stochastic',pi)]:
                v=backward(actions,env)
                for start in range(3):
                    scores=v[:,start]
                    np.testing.assert_allclose(scores,forward(actions,env,start),atol=2e-12,rtol=0)
                    assert (scores[:,1]<=scores[:,2]+1e-12).all()
                    if tag=='greedy' and start==2:
                        if arm=='masked':
                            match=base[(base.seed==seed)&(base.policy=='PPO capacity-masked')].sort_values('context')
                            check=match[['npv','pv_service','pv_workload']]
                        else:
                            match=refs[(refs.seed==seed)&(refs.arm==arm)].sort_values('context')
                            check=match[['npv','served','demand']]
                        np.testing.assert_allclose(scores,check,atol=1e-9,rtol=0)
                    for k,(npv,service,demand) in enumerate(scores):
                        rows.append([seed,arm,tag,start,k,k//3,rhos[k%3],npv,service,demand,100*service/demand if demand>0 else np.nan])
    df=pd.DataFrame(rows,columns='seed arm decision initial_load context profile rho npv served demand fulfilment_pct'.split())
    assert len(df)==5*5*2*3*12 and not df.duplicated(['seed','arm','decision','initial_load','context']).any()
    summary=df.groupby(['decision','initial_load','arm']).agg(npv=('npv','mean'),served=('served','sum'),demand=('demand','sum'),mean_context_service_pct=('fulfilment_pct','mean')).reset_index()
    summary['pooled_service_pct']=100*summary.served/summary.demand
    contrasts=[]
    for (kind,start),f in df.groupby(['decision','initial_load']):
        p=f.pivot_table(index=['seed','context'],columns='arm',values='npv')
        for name,a,b in [('capacity','full','masked'),('timing','B','late'),('site','B','A')]:
            gap=p[a]-p[b];paired=gap.groupby('seed').mean()
            contrasts.append([kind,start,name,a,b,gap.mean(),100*gap.mean()/p[b].mean(),int((paired>1e-9).sum()),int((gap>1e-9).sum()),int((gap< -1e-9).sum()),gap.min(),gap.max()])
    contrasts=pd.DataFrame(contrasts,columns='decision initial_load contrast informed comparator gain gain_pct paired_seed_wins context_seed_wins context_seed_losses worst_gap best_gap'.split())
    return {'profiles':df,'summary':summary,'contrasts':contrasts}


def main(verify):
    OUT.mkdir(exist_ok=True)
    tables=run()
    for name,table in tables.items():
        path=OUT/(name+'.csv')
        if verify:
            pd.testing.assert_frame_equal(pd.read_csv(path),table,rtol=1e-8,atol=1e-10,check_dtype=False)
        else:
            table.to_csv(path,index=False,float_format='%.13g')
    print(tables['summary'].query('initial_load==2').to_string(index=False))
    print(tables['contrasts'].to_string(index=False))
    print('Verified' if verify else 'Wrote',len(tables),'tables')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
