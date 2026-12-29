"""Exploratory economic-model uncertainty experiment.

Predefined disjoint calibration and stress grids. Train unchanged categorical PPO
on arithmetic mean transition rewards (not oracle labels). Parameters are hidden
and fixed within a model; a reactive policy's state transition is independent of
those parameters, so optimizing expected reward under the uniform scenario prior
is equivalent to optimizing mean expected return across those models.
The holdout grid is a sensitivity design, not sampled real hospital economics.
"""
import itertools, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import closure_mdp_gpu as m
import closure_ppo_gpu as p

O=Path('results')/'economic_uncertainty'
O.mkdir(parents=True,exist_ok=True)
TRAIN=list(itertools.product([.05,.10,.20],[.25,.34,.45],[.05,.08,.12]))
TEST=list(itertools.product([.04,.075,.15,.25],[.21,.29,.40,.52],[.04,.065,.10,.15]))
assert not set(TRAIN)&set(TEST)

def tables(deploy=.10,overcost=.34,capcost=.08):
    c=m.cost.copy();c[1:3]=capcost
    spare=np.minimum(.4,deploy*.5*(1/m.profiles-1))[:,None,None,None,:]
    cap=spare+.12*m.assets[m.safe][None,:,:,None,:]
    temp=np.zeros((m.U,2));temp[3,0]=.08;temp[4,1]=.08
    cap=cap+temp[None,None,:,None,:]
    flow=m.shock[None,None,None,:,None]*np.array([.6,.4])
    reg=np.minimum(flow,cap);rem=flow-reg;spare=cap-reg
    moved=np.minimum(rem[...,::-1],spare);reg=reg+moved;rem=rem-moved[...,::-1]
    ot=np.minimum(rem,.12);unit=.20*reg+(.20-overcost)*ot-.05*moved
    keep=m.MASK[None,:,:,None]
    a=np.where(keep,unit[...,0],0);b=np.where(keep,unit[...,1],0);s=np.where(keep,(reg+ot).sum(-1),0)
    expand=lambda x:np.repeat(x[:,:,None,:,:],m.R,axis=2)
    return expand(a+b),expand(s),expand(a),expand(b),c

def average(tabs):
    return tuple(np.mean([x[i] for x in tabs],axis=0) for i in range(5))

def opt(tab,k):
    cs,_,_,_,cost=tab; profile,rho=divmod(k,3)
    v=np.zeros((m.H+1,m.A,m.R));pi=np.zeros((m.H,m.A,m.R),int)
    for t in range(m.H-1,-1,-1):
        future=v[t+1,m.safe][:,None,:,:]
        q=-cost[None,None,:]+m.gamma*np.einsum('arun,rn->aru',cs[profile]+future,m.P[rho])
        q=np.where(m.MASK[:,None,:],q,-np.inf)
        pi[t]=np.argmax(q,axis=-1);v[t]=q.max(-1)
    return pi

def policies(tab,masked=False):
    if masked:tab=tuple(np.repeat(x.mean(axis=0,keepdims=True),m.C,axis=0) if j<4 else x for j,x in enumerate(tab))
    return np.stack([opt(tab,k) for k in range(m.K)],axis=1)

def value(tab,k,policy):
    # vectorized independent occupancy propagation, accounting identities checked
    cs,ss,pa,pb,cost=tab;profile,rho=divmod(k,3)
    mass=np.zeros((m.A,m.R));mass[m.EMPTY,2]=1; total=np.zeros(5)
    ai,ri=np.indices(mass.shape)
    for t in range(m.H):
        u=policy[t,k];assert m.MASK[ai,u].all()
        trans=mass[...,None]*m.P[rho][None,:,:]
        x=cs[profile,ai,ri,u];s=ss[profile,ai,ri,u];a=pa[profile,ai,ri,u];b=pb[profile,ai,ri,u]
        d=m.gamma**(t+1);f=m.gamma**t
        total+=np.array([d*(trans*x).sum()-f*(mass*cost[u]).sum(),d*(trans*s).sum(),d*(trans*a).sum()-f*(mass*cost[u]*np.isin(u,[1,3])).sum(),d*(trans*b).sum()-f*(mass*cost[u]*np.isin(u,[2,4])).sum(),d*(trans*m.shock).sum()])
        nxt=np.zeros_like(mass)
        np.add.at(nxt,m.NEXT[ai,u].ravel(),trans.reshape(-1,m.R));mass=nxt
    assert abs(total[0]-total[2]-total[3])<1e-10
    return total

def evaluate():
    nominal=tables();avg=average([tables(*x) for x in TRAIN])
    for a,b in zip(nominal,m.tables()):np.testing.assert_allclose(a,b,atol=1e-12)
    oracle=policies(nominal)
    for k in range(m.K):
        np.testing.assert_allclose(value(nominal,k,oracle),m.exact(k,oracle[:,k],tab=nominal),atol=1e-12)
        np.testing.assert_allclose(value(nominal,k,oracle)[0],m.bellman(k,tab=nominal)[0][0,m.EMPTY,2],atol=1e-12)
    fixed={'No response':[ (0,np.zeros_like(oracle)) ],'Nominal DP':[(0,oracle)],'Uncertainty DP full':[(0,policies(avg))],'Uncertainty DP masked':[(0,policies(avg,True))]}
    for name,path in [('Nominal PPO full',Path('results')),('Nominal PPO masked',Path('results')),('Uncertainty PPO full',O),('Uncertainty PPO masked',O)]:
        ma=int('masked' in name);fixed[name]=[(seed,np.load(path/f'closure_ppo_{seed}_{ma}.npz')['policy']) for seed in p.SEEDS]
    rows=[]
    for i,x in enumerate(TEST):
        tab=tables(*x);best=policies(tab); benchmarks=[value(tab,k,best)[0] for k in range(m.K)]
        for name,seed_pol in {**fixed,'Scenario-informed DP':[(0,best)]}.items():
          for seed,pol in seed_pol:
           for k in range(m.K):
            y=value(tab,k,pol);assert y[0]<=benchmarks[k]+1e-10
            rows.append([i,*x,k,name,seed,*y,benchmarks[k]-y[0],int(pol[0,k,m.EMPTY,2])])
    d=pd.DataFrame(rows,columns=['scenario','deployable_spare','emergency_cost','expansion_cost','context','policy','seed','npv','pv_service','npv_A','npv_B','pv_workload','regret','first_action'])
    d['fulfilment']=d.pv_service/d.pv_workload
    d.to_csv(O/'stress_evaluation.csv',index=False)
    s=d.groupby(['policy','scenario'])[['npv','regret','fulfilment']].mean().reset_index()
    summary=[]
    for name,g in s.groupby('policy'):
        tail=np.sort(g.npv.to_numpy())[:7]
        summary.append([name,g.npv.mean(),g.npv.min(),tail.mean(),g.regret.mean(),g.regret.max(),g.fulfilment.mean(),int((g.npv<0).sum())])
    z=pd.DataFrame(summary,columns=['policy','mean_npv','worst_npv','worst7_mean','mean_regret','max_regret','mean_fulfilment','negative_scenarios'])
    z.to_csv(O/'stress_summary.csv',index=False)
    print(z.to_string(index=False),flush=True)
    paired=d[d.policy.str.contains('PPO')].groupby(['policy','seed','scenario']).npv.mean().unstack(0)
    for mode in ['full','masked']:
        diff=paired[f'Uncertainty PPO {mode}']-paired[f'Nominal PPO {mode}']
        print(mode,'paired improvements by seed',diff.groupby('seed').mean().to_dict(),'scenario improved count',int((diff.groupby('scenario').mean()>0).sum()),flush=True)
    return z

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    if not args.verify:
        avg=average([tables(*x) for x in TRAIN]);original=m.tables
        m.cash,m.serv,m.profitA,m.profitB,m.COST=avg
        m.tables=lambda *a,**kw:avg
        dev=p.Device();hist=[]
        print('Expected-reward calibration',len(TRAIN),'models on',dev.dev.name,'transitions per fit',p.nactive*p.UPDATES,flush=True)
        for seed in p.SEEDS:
            for masked in [False,True]:
                z,v,pol,h=p.train(seed,masked,dev)
                np.savez_compressed(O/f'closure_ppo_{seed}_{int(masked)}.npz',logits=z,critic=v,policy=pol,history=np.array(h))
                hist.extend([[seed,int(masked),*r] for r in h])
                print('fit',seed,masked,h[-1],flush=True)
        pd.DataFrame(hist,columns=['seed','masked','update','transitions','training_mean_npv']).to_csv(O/'training.csv',index=False)
        (O/'protocol.json').write_text(json.dumps(dict(train=TRAIN,test=TEST,parameter_order=['deployable_spare','emergency_cost','expansion_cost'],seeds=p.SEEDS,active_per_fit=p.nactive*p.UPDATES,total_active=p.nactive*p.UPDATES*10,device=dev.dev.name,gpu_kernel_seconds=dev.sec,objective='mean transition reward across 27 models; reactive hidden-economics policy; 64 disjoint stress models'),indent=2))
        m.tables=original
    evaluate()
if __name__=='__main__':main()
