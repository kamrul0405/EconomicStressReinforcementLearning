"""Value of a noisy referral signal, with matched compute and symmetrically uncertain routing."""
import argparse,json,time,itertools,gzip
from pathlib import Path
import numpy as np,pandas as pd
import closure_mdp_gpu as m,closure_ppo_gpu as p,economic_uncertainty as eu,routing_uncertainty as ru
O=Path('results/route_signal');O.mkdir(exist_ok=True,parents=True)
ANCHORS=np.array([.10,.30,.50,.70,.90])
TEST_ROUTES=[.01,.05,.20,.40,.55,.60,.75,.85,.95,.99]
TEST=list(itertools.product(eu.TEST,TEST_ROUTES))
assert not set(ANCHORS)&set(TEST_ROUTES)
ORIG=dict(K=m.K,C=m.C,N=m.N,NM=m.NM,valid=m.valid.copy(),state_mask=m.state_mask.copy(),mask_index=m.mask_index.copy(),tables=m.tables,cash=m.cash,serv=m.serv,profitA=m.profitA,profitB=m.profitB,COST=m.COST)
BASE_PATHS=p.PATHS;BASE_ACTIVE=p.nactive
def by_bin():
 return [eu.average([ru.tables(*e,float(s)) for e in eu.TRAIN]) for s in ANCHORS]
def reset():
 for k,v in ORIG.items():setattr(m,k,v)
 for k in ['K','N','NM']:setattr(p,k,ORIG[k])
 p.PATHS=BASE_PATHS;p.nactive=BASE_ACTIVE
def train_config(observed,mult):
 reset();tabs=by_bin()
 if observed:
  tab=tuple(np.concatenate([t[i] for t in tabs],axis=0) if i<4 else tabs[0][i] for i in range(5))
  m.C=ORIG['C']*len(tabs);m.K=ORIG['K']*len(tabs);m.N=m.H*m.K*m.A*m.R
  p.K,p.N=m.K,m.N
  states=np.arange(m.N);r=states%m.R;a=(states//m.R)%m.A;k=(states//(m.R*m.A))%m.K;t=states//(m.R*m.A*m.K)
  m.valid=states[m.assets[a].sum(1)<=t]
  m.state_mask=np.broadcast_to(m.MASK[a],(m.N,m.U)).copy()
  m.mask_index=(((t*3+(k%3))*m.A+a)*3+r).astype('i')
 else:tab=eu.average(tabs)
 m.cash,m.serv,m.profitA,m.profitB,m.COST=tab;m.tables=lambda *args,**kw:tab
 p.PATHS=BASE_PATHS*mult;p.nactive=p.PATHS//m.H*m.H*(m.H+1)//2
 return tab
def train():
 rows=[];t0=time.time();meta=[]
 for mult in [1,5]:
  for observed in [False,True]:
   tab=train_config(observed,mult);dev=p.Device()
   tag=f'budget{mult}_obs{int(observed)}'
   print(tag,dev.dev.name,'active/fit',p.nactive*p.UPDATES,'states',m.N,flush=True)
   for seed in p.SEEDS:
    z,v,pol,h=p.train(seed,False,dev)
    np.savez_compressed(O/f'{tag}_seed{seed}.npz',logits=z,critic=v,policy=pol,history=np.array(h))
    rows.extend([[mult,int(observed),seed,*a] for a in h]);print(tag,seed,h[-1],flush=True)
   meta.append(dict(multiplier=mult,observed=observed,states=m.N,active_per_fit=p.nactive*p.UPDATES,total_transitions=p.nactive*p.UPDATES*5,gpu_kernel_seconds=dev.sec))
 reset();pd.DataFrame(rows,columns=['budget_mult','observed','seed','update','transitions','training_mean_npv']).to_csv(O/'training.csv',index=False)
 (O/'protocol.json').write_text(json.dumps(dict(anchors=ANCHORS.tolist(),train_economics=eu.TRAIN,test_economics=eu.TEST,test_routes=TEST_ROUTES,tests=len(TEST),seeds=p.SEEDS,budgets=meta,device=dev.dev.name,elapsed_seconds=time.time()-t0,signal_design='True share quantized to nearest anchor; independently fixed within episode. Wrong signal is equally likely adjacent anchor, or only neighbor at edge. Mixtures 0,25,50,75,100% correct are scenario assumptions, not estimated classification performance. Symmetric training allows reversal. Same active transition budget for hidden and observed conditions.'),indent=2))
def signal_weights(share):
 b=int(np.argmin(np.abs(ANCHORS-share)));adj=[i for i in [b-1,b+1] if 0<=i<len(ANCHORS)]
 w=np.zeros(len(ANCHORS));w[b]=1;bad=np.zeros_like(w);bad[adj]=1/len(adj)
 return b,w,bad
def eval():
 reset();tabs=by_bin();hiddenDP=eu.policies(eu.average(tabs));binDP=np.stack([eu.policies(t) for t in tabs])
 # policies per paired seed for both budgets - hidden, then bins
 pols=[hiddenDP,*list(binDP)];labels=[(0,0,'dp_hidden',-1),*[(0,0,'dp_signal',j) for j in range(len(ANCHORS))]]
 for mult in [1,5]:
  for seed in p.SEEDS:
   ph=np.load(O/f'budget{mult}_obs0_seed{seed}.npz')['policy']
   ps=np.load(O/f'budget{mult}_obs1_seed{seed}.npz')['policy'].reshape(m.H,len(ANCHORS),m.K,m.A,m.R)
   pols.append(ph);labels.append((mult,seed,'ppo_hidden',-1))
   for b in range(len(ANCHORS)):pols.append(ps[:,b]);labels.append((mult,seed,'ppo_signal',b))
 pols=np.stack(pols);rows=[]
 for i,(econ,share) in enumerate(TEST):
  tab=ru.tables(*econ,share);best=eu.policies(tab);z=np.concatenate([pols,best[None]])
  b,ok,bad=signal_weights(share)
  for k in range(m.K):
   y=ru.evaluate_many(tab,k,z);oracle=y[-1,0];assert (y[:,0]<=oracle+1e-10).all()
   if i in [0,len(TEST)-1]:
    np.testing.assert_allclose(y[-1],eu.value(tab,k,best),atol=1e-12)
   # use explicit conditional means for correct and adjacent incorrect signal (episode mixture).
   for mult,seed in [(0,0),*[(q,s) for q in [1,5] for s in p.SEEDS]]:
    family='dp' if mult==0 else 'ppo';ix=labels.index((mult,seed,family+'_hidden',-1))
    js=[labels.index((mult,seed,family+'_signal',j)) for j in range(len(ANCHORS))]
    ys=y[js];right=ok@ys;wrong=bad@ys;random=ys.mean(0)
    for name,accuracy,a in [('hidden',-1.,y[ix]),('random_signal',-1.,random),*[(f'signal_{int(q*100)}',q,q*right+(1-q)*wrong) for q in [0,.25,.5,.75,1]]]:
     rows.append([i,*econ,share,k,mult,seed,family,name,accuracy,*a,oracle-a[0]])
   rows.append([i,*econ,share,k,-1,0,'oracle','scenario_oracle',1.,*y[-1],0.])
  if (i+1)%80==0:print('evaluation',i+1,flush=True)
 df=pd.DataFrame(rows,columns=['scenario','deployable_spare','emergency_cost','expansion_cost','share_A','context','budget_mult','seed','family','method','accuracy','npv','pv_service','npv_A','npv_B','pv_workload','regret'])
 df['fulfilment']=df.pv_service/df.pv_workload
 with (O/'evaluation.csv.gz').open('wb') as f,gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as gz:gz.write(df.to_csv(index=False).encode())
 s=df.groupby(['budget_mult','family','method','scenario'])[['npv','regret','fulfilment']].mean().reset_index()
 out=s.groupby(['budget_mult','family','method']).agg(mean_npv=('npv','mean'),mean_regret=('regret','mean'),mean_fulfilment=('fulfilment','mean'),worst_npv=('npv','min'),negative_scenarios=('npv',lambda v:int((v<0).sum()))).reset_index()
 out.to_csv(O/'summary.csv',index=False);print(out.to_string(index=False))
 by=df.groupby(['budget_mult','family','method','share_A'])[['npv','regret','fulfilment']].mean().reset_index();by.to_csv(O/'by_route.csv',index=False)
 # Accuracy threshold for conditional-policy expected value to exceed hidden baseline, if possible.
 r=[]
 for (mult,fam),g in out[out.family!='oracle'].groupby(['budget_mult','family']):
  q=g.set_index('method').mean_npv;lo=q['signal_0'];hi=q['signal_100'];base=q['hidden']
  threshold=(base-lo)/(hi-lo) if hi!=lo else np.nan
  r.append(dict(budget_mult=mult,family=fam,hidden_npv=base,correct_npv=hi,wrong_npv=lo,raw_accuracy_threshold=threshold,correct_signal_gain=hi-base,wrong_signal_gain=lo-base))
 pd.DataFrame(r).to_csv(O/'thresholds.csv',index=False);print(pd.DataFrame(r).to_string(index=False))
 # Matched seed effect (fixed scenario/contexts), not uncertainty over actual markets.
 pa=df[(df.family=='ppo')&df.method.isin(['hidden','signal_100','signal_0','signal_75'])].groupby(['budget_mult','seed','method']).npv.mean().unstack(-1).reset_index()
 for k in ['signal_100','signal_0','signal_75']:pa[k+'_minus_hidden']=pa[k]-pa.hidden
 pa.to_csv(O/'paired_seeds.csv',index=False)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');a=parser.parse_args()
 if not a.verify:train()
 eval()
