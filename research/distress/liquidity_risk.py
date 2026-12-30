"""Funding risk in the original economic-stress MDP.
Incremental cash, reserve and NPV are normalized model units; no real insolvency probabilities.
All 3^6 demand paths are enumerated with exact Markov probabilities. The liquidity
control is a conservatively discretised exact model comparator, not a newly trained RL agent.
"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import closure_mdp_gpu as m
from adaptive_value import fixed
O=Path('results')/'liquidity';O.mkdir(exist_ok=True,parents=True)
TAB=m.tables();cs,ss,_,_,cost=TAB
PATHS=np.array(list(itertools.product(range(m.R),repeat=m.H)),dtype=int)
SEEDS=[21,42,63,84,105]
RESERVES=np.arange(0,0.301,0.01)
def quantile(x,p,q):
 order=np.argsort(x);return x[order[np.searchsorted(np.cumsum(p[order]),q,side='left')]]
def evaluate(k,policy,reserve=None,step=None):
 profile,rho=divmod(k,3);n=len(PATHS);pr=np.ones(n);a=np.full(n,m.EMPTY);r=np.full(n,2)
 bal=np.zeros(n);peak=np.zeros(n);npv=np.zeros(n);service=np.zeros(n);work=np.zeros(n)
 grid=None if reserve is None else np.full(n,int(round(reserve/step)))
 for t in range(m.H):
  rn=PATHS[:,t];pr*=m.P[rho,r,rn]
  u=policy[t,a,r] if grid is None else policy[t,a,r,grid]
  assert (u>=0).all() and m.MASK[a,u].all()
  pay=cost[u];earn=cs[profile,a,r,u,rn]; served=ss[profile,a,r,u,rn]
  if grid is not None:
   assert (grid*step>=pay-1e-12).all()
   grid=np.floor((grid*step-pay+earn)/step+1e-9).astype(int)
   assert (grid>=0).all();grid=np.minimum(grid,policy.shape[-1]-1)
  bal-=pay;peak=np.maximum(peak,-bal)
  bal+=earn;peak=np.maximum(peak,-bal)
  npv+=m.gamma**t*(-pay)+m.gamma**(t+1)*earn
  service+=m.gamma**(t+1)*served;work+=m.gamma**(t+1)*m.shock[rn]
  a=m.NEXT[a,u];r=rn
 assert np.isclose(pr.sum(),1)
 if reserve is not None:assert (peak<=reserve+1e-10).all()
 return pr,peak,npv,service,work
def robust_dp(k,step):
 # All demand paths must remain feasible, not merely the average cash path.
 # Cash can be reused within the project; no borrowing, cash interest, refinancing,
 # external support, liquidation recovery or working capital outside this model.
 profile,rho=divmod(k,3);B=int(round(1/step))+1
 balances=np.arange(B)*step
 v=np.zeros((m.H+1,m.A,m.R,B));policy=np.full((m.H,m.A,m.R,B),-1,dtype=np.int8)
 for t in range(m.H-1,-1,-1):
  v[t].fill(-np.inf)
  for a,r in itertools.product(range(m.A),range(m.R)):
   for u in np.where(m.MASK[a])[0]:
    new=np.floor((balances[:,None]-cost[u]+cs[profile,a,r,u][None,:])/step+1e-9).astype(int)
    valid=(balances>=cost[u]-1e-12)&np.all(new>=0,axis=1)
    future=v[t+1,m.NEXT[a,u],np.arange(m.R)[None,:],np.clip(new,0,B-1)]
    valid&=np.isfinite(future).all(axis=1)
    score=-cost[u]+m.gamma*((cs[profile,a,r,u]+future)@m.P[rho,r])
    improve=valid&(score>v[t,a,r]+1e-12)
    v[t,a,r,improve]=score[improve];policy[t,a,r,improve]=u
 return v,policy
def main():
 rows=[];curves=[];robust=[]
 for k in range(m.K):
  full=m.bellman(k,tab=TAB)[2];fix,_=fixed(k)
  policies=[('Exact NPV',0,full),('Fixed plan',0,fix),('No response',0,np.zeros_like(full))]
  for seed in SEEDS:
   for masked in [False,True]:
    f=np.load(f'results/closure_ppo_{seed}_{int(masked)}.npz')
    policies.append(('PPO masked' if masked else 'PPO full',seed,f['policy'][:,k]))
  for label,seed,pol in policies:
   pr,peak,npv,service,work=evaluate(k,pol)
   ex=m.exact(k,pol,tab=TAB)
   np.testing.assert_allclose([pr@npv,pr@service,pr@work],ex[[0,1,4]],atol=1e-10)
   rows.append(dict(context=k,rho=m.RHOS[k%3],policy=label,seed=seed,npv=pr@npv,buffer_mean=pr@peak,buffer_p95=quantile(peak,pr,.95),buffer_worst=peak.max(),prob_negative_npv=pr[npv< -1e-12].sum()))
   for b in RESERVES:
    shortage=peak>b+1e-10
    curves.append(dict(context=k,rho=m.RHOS[k%3],policy=label,seed=seed,reserve=b,shortfall_probability=pr[shortage].sum(),positive_npv_shortfall_probability=pr[shortage&(npv>1e-12)].sum(),expected_shortfall=pr@np.maximum(peak-b,0)))
  for step in [.002,.001]:
   v,pol=robust_dp(k,step)
   # monotonic solvency and convergence to financial optimum with generous reserve
   feasible=np.isfinite(v[0,m.EMPTY,2]);assert feasible[-1]
   assert np.all(np.diff(feasible.astype(int))>=0)
   np.testing.assert_allclose(v[0,m.EMPTY,2,-1],m.exact(k,full,tab=TAB)[0],atol=1e-10)
   for b in RESERVES:
    bi=int(round(b/step));value=v[0,m.EMPTY,2,bi]
    if np.isfinite(value):
     pr,peak,npv,service,work=evaluate(k,pol,b,step)
     np.testing.assert_allclose(pr@npv,value,atol=1e-10);assert value<=m.exact(k,full,tab=TAB)[0]+1e-10
     robust.append(dict(context=k,rho=m.RHOS[k%3],reserve=b,step=step,feasible=True,npv=value,fulfilment=(pr@service)/(pr@work),first_action=m.actions[pol[0,m.EMPTY,2,bi]]))
    else:robust.append(dict(context=k,rho=m.RHOS[k%3],reserve=b,step=step,feasible=False,npv=np.nan,fulfilment=np.nan,first_action='infeasible'))
 d=pd.DataFrame(rows);c=pd.DataFrame(curves);r=pd.DataFrame(robust)
 d.to_csv(O/'funding_requirement.csv',index=False);c.to_csv(O/'shortfall_curves.csv',index=False);r.to_csv(O/'reserve_constrained_dp.csv',index=False)
 print('Policy averages:',d.groupby('policy')[['npv','buffer_mean','buffer_p95','buffer_worst','prob_negative_npv']].mean().to_string())
 for b in [.08,.10,.12,.15,.20]:
  print('reserve',b, c[np.isclose(c.reserve,b)].groupby('policy')[['shortfall_probability','positive_npv_shortfall_probability']].mean().to_string())
 print('High/high persistent:',d[d.context==11].to_string(index=False))
 print(r[(r.context==11)&(r.step==.001)&(r.reserve.isin([.08,.10,.12,.15,.20,.25,.30]))].to_string(index=False))
 print('Robust feasibility:',r[r.step==.001].groupby('reserve').feasible.sum().to_string())
if __name__=='__main__':main()
