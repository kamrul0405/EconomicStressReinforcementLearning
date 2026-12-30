"""Matched PPO under uncertain routing and economics; all held-out models exact-evaluated."""
import argparse,itertools,json,time,gzip
from pathlib import Path
import numpy as np,pandas as pd
import closure_mdp_gpu as m,closure_ppo_gpu as p,economic_uncertainty as eu
O=Path('results/routing_uncertainty');O.mkdir(exist_ok=True,parents=True)
# Broad, independently fixed stress grid motivated by pre-referral concentration (not fitted flows).
TRAIN_ROUTES=[.50,.65,.80,.95];TEST_ROUTES=[.55,.60,.70,.75,.85,.90,.99]
TRAIN=list(itertools.product(eu.TRAIN,TRAIN_ROUTES));TEST=list(itertools.product(eu.TEST,TEST_ROUTES))
assert not set(TRAIN)&set(TEST) and not set(TRAIN_ROUTES)&set(TEST_ROUTES)
def tables(deploy=.10,overcost=.34,capcost=.08,share=.60):
 c=m.cost.copy();c[1:3]=capcost
 spare=np.minimum(.4,deploy*.5*(1/m.profiles-1))[:,None,None,None,:]
 cap=spare+.12*m.assets[m.safe][None,:,:,None,:]
 temp=np.zeros((m.U,2));temp[3,0]=.08;temp[4,1]=.08
 cap=cap+temp[None,None,:,None,:]
 flow=m.shock[None,None,None,:,None]*np.array([share,1-share]);reg=np.minimum(flow,cap);rem=flow-reg;spare=cap-reg
 moved=np.minimum(rem[...,::-1],spare);reg+=moved;rem-=moved[...,::-1]
 ot=np.minimum(rem,.12);unit=.20*reg+(.20-overcost)*ot-.05*moved
 keep=m.MASK[None,:,:,None];a=np.where(keep,unit[...,0],0);b=np.where(keep,unit[...,1],0);s=np.where(keep,(reg+ot).sum(-1),0)
 expand=lambda x:np.repeat(x[:,:,None,:,:],m.R,axis=2)
 return expand(a+b),expand(s),expand(a),expand(b),c
def average():
 return eu.average([tables(*econ,s) for econ,s in TRAIN])
def evaluate_many(tab,k,pols):
 cs,ss,pa,pb,cost=tab;profile,rho=divmod(k,3)
 n=len(pols);mass=np.zeros((n,m.A,m.R));mass[:,m.EMPTY,2]=1
 ai,ri=np.indices((m.A,m.R));tot=np.zeros((n,5))
 si=np.arange(n)[:,None,None,None]
 for t in range(m.H):
  u=pols[:,t,k];assert m.MASK[ai,u].all()
  trans=mass[...,None]*m.P[rho][None,None,:,:]
  x=cs[profile,ai,ri,u];s=ss[profile,ai,ri,u];a=pa[profile,ai,ri,u];b=pb[profile,ai,ri,u]
  d=m.gamma**(t+1);f=m.gamma**t
  S=lambda q:q.sum(axis=tuple(range(1,q.ndim)))
  tot[:,0]+=d*S(trans*x)-f*S(mass*cost[u]);tot[:,1]+=d*S(trans*s)
  tot[:,2]+=d*S(trans*a)-f*S(mass*cost[u]*np.isin(u,[1,3]));tot[:,3]+=d*S(trans*b)-f*S(mass*cost[u]*np.isin(u,[2,4]));tot[:,4]+=d*S(trans*m.shock)
  nxt=np.zeros_like(mass)
  np.add.at(nxt,(si,m.NEXT[ai,u][...,None],np.arange(m.R)[None,None,None,:]),trans)
  mass=nxt
 np.testing.assert_allclose(tot[:,0],tot[:,2]+tot[:,3],atol=1e-10)
 return tot
def train():
 nom=tables()
 for a,b in zip(nom,m.tables()):np.testing.assert_allclose(a,b,atol=1e-12)
 avg=average();orig=m.tables;m.cash,m.serv,m.profitA,m.profitB,m.COST=avg;m.tables=lambda *args,**kw:avg
 d=p.Device();hist=[];t0=time.time()
 print('GPU',d.dev.name,'active transitions per fit',p.nactive*p.UPDATES,'training scenarios',len(TRAIN),flush=True)
 for seed in p.SEEDS:
  for masked in [False,True]:
   z,v,pol,h=p.train(seed,masked,d)
   np.savez_compressed(O/f'closure_ppo_{seed}_{int(masked)}.npz',logits=z,critic=v,policy=pol,history=np.array(h));hist.extend([[seed,int(masked),*r] for r in h]);print('fit',seed,masked,h[-1],flush=True)
 pd.DataFrame(hist,columns=['seed','masked','update','transitions','training_mean_npv']).to_csv(O/'training.csv',index=False)
 (O/'protocol.json').write_text(json.dumps(dict(train_economics=eu.TRAIN,train_routes=TRAIN_ROUTES,test_economics=eu.TEST,test_routes=TEST_ROUTES,train_n=len(TRAIN),test_n=len(TEST),seeds=p.SEEDS,active_per_fit=p.nactive*p.UPDATES,active_total=p.nactive*p.UPDATES*10,device=d.dev.name,gpu_kernel_seconds=d.sec,wall_seconds=time.time()-t0,interpretation='Independent routing/economics scenario grids, not actual probability estimates. Fixed uniform training weights.'),indent=2))
 m.tables=orig
def eval():
 nom=tables();avg=average();baseavg=eu.average([eu.tables(*x) for x in eu.TRAIN])
 fixed=[('No response',0,np.zeros((m.H,m.K,m.A,m.R),int)),('Nominal DP',0,eu.policies(nom)),('Economics DP',0,eu.policies(baseavg)),('Joint DP full',0,eu.policies(avg)),('Joint DP masked',0,eu.policies(avg,True))]
 for name,path in [('Nominal PPO',Path('results')),('Economics PPO',Path('results/economic_uncertainty')),('Joint PPO',O)]:
  for masked in [False,True]:
   for seed in p.SEEDS:
    fixed.append((name+(' masked' if masked else ' full'),seed,np.load(path/f'closure_ppo_{seed}_{int(masked)}.npz')['policy']))
 names=[x[:2] for x in fixed]+[('Scenario oracle',0)]
 pol=np.stack([x[2] for x in fixed])
 rows=[]
 for i,(econ,share) in enumerate(TEST):
  tab=tables(*econ,share);best=eu.policies(tab)
  z=np.concatenate([pol,best[None]])
  for k in range(m.K):
   y=evaluate_many(tab,k,z);oracle=y[-1,0]
   assert (y[:,0]<=oracle+1e-10).all()
   if i in [0,len(TEST)-1]:
    for j in [0,3,len(z)-1]:np.testing.assert_allclose(y[j],eu.value(tab,k,z[j]),atol=1e-12)
   for j,(name,seed) in enumerate(names):rows.append([i,*econ,share,k,name,seed,*y[j],oracle-y[j,0],int(z[j,0,k,m.EMPTY,2])])
  if (i+1)%64==0:print('evaluated',i+1,flush=True)
 df=pd.DataFrame(rows,columns=['scenario','deployable_spare','emergency_cost','expansion_cost','share_A','context','policy','seed','npv','pv_service','npv_A','npv_B','pv_workload','regret','first_action'])
 df['fulfilment']=df.pv_service/df.pv_workload
 # Save deterministic gzip, no timestamp.
 with gzip.GzipFile(filename='',mode='wb',fileobj=(O/'stress_evaluation.csv.gz').open('wb'),mtime=0) as gz:gz.write(df.to_csv(index=False).encode())
 group=df.groupby(['policy','scenario'])[['npv','regret','fulfilment']].mean().reset_index()
 summary=group.groupby('policy').agg(mean_npv=('npv','mean'),worst_npv=('npv','min'),mean_regret=('regret','mean'),max_regret=('regret','max'),mean_fulfilment=('fulfilment','mean'),negative_scenarios=('npv',lambda x:(x<0).sum())).reset_index()
 summary.to_csv(O/'summary.csv',index=False);print(summary.to_string(index=False))
 route=df.groupby(['policy','share_A'])[['npv','regret','fulfilment']].mean().reset_index();route.to_csv(O/'by_route.csv',index=False)
 pair=df[df.policy.isin(['Joint PPO full','Economics PPO full','Nominal PPO full'])].groupby(['policy','seed','scenario']).npv.mean().unstack(0)
 pd.DataFrame({'joint_minus_econ':pair['Joint PPO full']-pair['Economics PPO full'],'joint_minus_nominal':pair['Joint PPO full']-pair['Nominal PPO full']}).reset_index().to_csv(O/'paired_full.csv',index=False)
 print('improvement vs econ by seed', (pair['Joint PPO full']-pair['Economics PPO full']).groupby('seed').mean().to_dict(),flush=True)
 print('improved vs econ scenarios',int(((pair['Joint PPO full']-pair['Economics PPO full']).groupby('scenario').mean()>1e-12).sum()),'/',len(TEST))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');a=parser.parse_args()
 if not a.verify:train()
 eval()
