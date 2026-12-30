"""Noise-aware policy: train on Bayesian conditional mean cash flows for a reported routing bin."""
import argparse,itertools,time,json,gzip
from pathlib import Path
import numpy as np,pandas as pd
import closure_mdp_gpu as m,closure_ppo_gpu as p,economic_uncertainty as eu,routing_uncertainty as ru,route_signal as rs
O=Path('results/route_noise');O.mkdir(exist_ok=True,parents=True)
Q=.50;B=len(rs.ANCHORS);MULT=5
def conditional_tables():
 tabs=rs.by_bin();conf=np.zeros((B,B))
 for true in range(B):
  conf[true,true]=Q;adj=[i for i in [true-1,true+1] if 0<=i<B];conf[true,adj]=(1-Q)/len(adj)
 # Uniform prior over true grid, posterior conditioned on reported bin.
 post=conf/np.sum(conf,axis=0,keepdims=True)
 out=[tuple(np.sum([post[t,b]*tabs[t][i] for t in range(B)],axis=0) for i in range(5)) for b in range(B)]
 np.testing.assert_allclose(post.sum(axis=0),1,atol=1e-12)
 return out,conf,post
def train():
 rs.train_config(True,MULT);tabs,conf,post=conditional_tables()
 tab=tuple(np.concatenate([t[k] for t in tabs],axis=0) if k<4 else tabs[0][k] for k in range(5))
 m.cash,m.serv,m.profitA,m.profitB,m.COST=tab;m.tables=lambda *args,**kw:tab
 dev=p.Device();hist=[];t=time.time()
 for seed in p.SEEDS:
  z,v,pol,h=p.train(seed,False,dev);np.savez_compressed(O/f'noise_aware_seed{seed}.npz',logits=z,critic=v,policy=pol,history=np.array(h));hist.extend([[seed,*a] for a in h]);print('noise-aware GPU PPO',seed,h[-1],flush=True)
 pd.DataFrame(hist,columns=['seed','update','transitions','training_mean_npv']).to_csv(O/'training.csv',index=False)
 (O/'protocol.json').write_text(json.dumps(dict(training_signal_accuracy=Q,prior='equal true routing bins and 27 economic models',confusion=conf.tolist(),conditional_true_given_reported=post.tolist(),seeds=p.SEEDS,route_anchors=rs.ANCHORS.tolist(),same_active_per_fit_as_boosted_clean=p.nactive*p.UPDATES,total_active=p.nactive*p.UPDATES*5,device=dev.dev.name,gpu_kernel_seconds=dev.sec,elapsed_seconds=time.time()-t,assumption='Signal fixed for episode; training posterior uses known hypothetical confusion; held-out routes and economics disjoint. No accuracy inferred from observed Medicare pilot.'),indent=2))
 rs.reset()
def eval():
 rs.reset();tabs,_,_=conditional_tables();dps=np.stack([eu.policies(t) for t in tabs])
 pols=[*list(dps)];labels=[('dp',0,j) for j in range(B)]
 for seed in p.SEEDS:
  a=np.load(O/f'noise_aware_seed{seed}.npz')['policy'].reshape(m.H,B,m.K,m.A,m.R)
  for b in range(B):pols.append(a[:,b]);labels.append(('ppo',seed,b))
 pols=np.stack(pols);rows=[]
 for i,(econ,share) in enumerate(rs.TEST):
  tab=ru.tables(*econ,share);_,ok,bad=rs.signal_weights(share)
  for k in range(m.K):
   y=ru.evaluate_many(tab,k,pols)
   for family,seed in [('dp',0),*[('ppo',s) for s in p.SEEDS]]:
    a=y[[labels.index((family,seed,j)) for j in range(B)]]
    correct=ok@a;wrong=bad@a
    for q in [0,.25,.50,.75,1.]:
     v=q*correct+(1-q)*wrong
     rows.append([i,*econ,share,k,family,seed,q,*v])
  if (i+1)%160==0:print('evaluated noise-aware',i+1,flush=True)
 d=pd.DataFrame(rows,columns=['scenario','deployable_spare','emergency_cost','expansion_cost','share_A','context','family','seed','accuracy','npv','pv_service','npv_A','npv_B','pv_workload'])
 d['fulfilment']=d.pv_service/d.pv_workload
 with (O/'evaluation.csv.gz').open('wb') as f,gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:z.write(d.to_csv(index=False).encode())
 s=d.groupby(['family','accuracy','scenario'])[['npv','fulfilment']].mean().reset_index();o=s.groupby(['family','accuracy']).agg(mean_npv=('npv','mean'),mean_fulfilment=('fulfilment','mean'),worst_npv=('npv','min'),negative_scenarios=('npv',lambda x:int((x<0).sum()))).reset_index()
 o.to_csv(O/'summary.csv',index=False);print(o.to_string(index=False))
 baseline=pd.read_csv(rs.O/'summary.csv');p1=baseline[(baseline.family=='ppo')&(baseline.budget_mult==5)].set_index('method')
 o=o[o.family=='ppo'].copy();o['clean_trained_npv']=[p1.loc[f'signal_{int(q*100)}','mean_npv'] for q in o.accuracy];o['hidden_npv']=p1.loc['hidden','mean_npv'];o['diff_vs_clean']=o.mean_npv-o.clean_trained_npv;o['diff_vs_hidden']=o.mean_npv-o.hidden_npv
 o.to_csv(O/'comparison.csv',index=False);print(o.to_string(index=False))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');a=parser.parse_args()
 if not a.verify:train()
 eval()
