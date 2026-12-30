"""Paired Monte Carlo out-of-model stress paths of frozen PPO policies.
Uniform sampling over the 64 held-out economic settings, 12 contexts, and five
training seeds is an experimental weighting, not an inferred market distribution.
"""
from pathlib import Path
import numpy as np,pandas as pd,json
import closure_mdp_gpu as m
import economic_uncertainty as e
O=Path('results')/'monte_carlo';O.mkdir(parents=True,exist_ok=True)
N=120_000; RNG_SEED=20261230; RESERVE=.10; SEEDS=[21,42,63,84,105]
def paths(scenario,context,seedix,random_demand,policies,tabs):
 # Same context, seed and demand randomness in all policy variants.
 n=len(context);r=np.full(n,2);a=np.full(n,m.EMPTY);balance=np.zeros(n)
 pv=np.zeros(n);pvpath=np.zeros((n,2*m.H+1));fund=np.zeros_like(pvpath)
 service=np.zeros(n);work=np.zeros(n);demands=np.zeros((n,m.H),np.int8)
 cash=np.stack([t[0] for t in tabs]);serv=np.stack([t[1] for t in tabs]);cost=np.stack([t[4] for t in tabs]);profile=context//3;rh=context%3
 for t in range(m.H):
  rn=np.sum(random_demand[:,t,None]>m.cdf[rh,r],axis=1)
  assert (rn<m.R).all()
  u=policies[seedix,t,context,a,r];assert m.MASK[a,u].all()
  payment=cost[scenario,u];contribution=cash[scenario,profile,a,r,u,rn]
  balance-=payment;pv-=m.gamma**t*payment
  fund[:,2*t+1]=balance;pvpath[:,2*t+1]=pv
  balance+=contribution;pv+=m.gamma**(t+1)*contribution
  fund[:,2*t+2]=balance;pvpath[:,2*t+2]=pv
  service+=m.gamma**(t+1)*serv[scenario,profile,a,r,u,rn]
  work+=m.gamma**(t+1)*m.shock[rn]
  a=m.NEXT[a,u];r=rn;demands[:,t]=rn
 return pvpath,fund,service,work,demands
def metrics(name,path,fund,service,work):
 v=path[:,-1];peak=np.maximum.accumulate(path,axis=1);draw=(peak-path).max(axis=1);requirement=-fund.min(axis=1)
 sort=np.sort(v);k=int(.05*len(v));tail=sort[:k].mean()
 return dict(policy=name,n=len(v),mean_npv=v.mean(),mc_se_npv=v.std(ddof=1)/np.sqrt(len(v)),median_npv=np.median(v),p05_npv=np.quantile(v,.05),p95_npv=np.quantile(v,.95),lower5_mean_npv=tail,loss_probability=np.mean(v<0),mean_peak_to_trough_drawdown=draw.mean(),p95_drawdown=np.quantile(draw,.95),shortfall_probability=np.mean(requirement>RESERVE+1e-10),positive_npv_shortfall_probability=np.mean((requirement>RESERVE+1e-10)&(v>0)),p95_reserve_requirement=np.quantile(requirement,.95),discounted_service_ratio=service.sum()/work.sum())
def main():
 rng=np.random.default_rng(RNG_SEED)
 scenario=rng.integers(len(e.TEST),size=N);context=rng.integers(m.K,size=N);seedix=rng.integers(len(SEEDS),size=N);u=rng.random((N,m.H));tabs=[e.tables(*t) for t in e.TEST]
 nominal=np.stack([np.load(f'results/closure_ppo_{s}_0.npz')['policy'] for s in SEEDS])
 robust=np.stack([np.load(f'results/economic_uncertainty/closure_ppo_{s}_0.npz')['policy'] for s in SEEDS])
 controls={'Nominal PPO full':nominal,'Uncertainty PPO full':robust,'No response':np.zeros_like(nominal)}
 summary=[];details={};times=np.ravel(np.column_stack([np.arange(m.H),np.arange(1,m.H+1)]));times=np.r_[0,times]
 quantiles=[];selected=[];raw={}
 for name,pol in controls.items():
  x,b,service,work,demands=paths(scenario,context,seedix,u,pol,tabs)
  if details:np.testing.assert_array_equal(demands,raw['demand_paths'])
  raw['demand_paths']=demands
  key=name.lower().replace(' ','_');raw[key+'_terminal_npv']=x[:,-1];raw[key+'_max_drawdown']=(np.maximum.accumulate(x,axis=1)-x).max(axis=1);raw[key+'_funding_requirement']=-b.min(axis=1);raw[key+'_service']=service;raw[key+'_workload']=work
  s=metrics(name,x,b,service,work);summary.append(s);details[name]=x[:,-1]
  # Each complete demand path and terminal risk output is retained. Figure shows an unselected random subset,
  # plus bands, not the best paths.
  for j,t in enumerate(times):
   v=x[:,j];quantiles.append(dict(policy=name,event=j,year=t,mean=v.mean(),p05=np.quantile(v,.05),p25=np.quantile(v,.25),median=np.median(v),p75=np.quantile(v,.75),p95=np.quantile(v,.95)))
  # First 180 iid paths from a single common draw
  for i in range(180):
   for j,t in enumerate(times):selected.append(dict(policy=name,draw=i,event=j,year=t,npv=x[i,j]))
 # Bound sample mean by exact expected value calculated on identical scenario design.
 exact=pd.read_csv('results/economic_uncertainty/stress_evaluation.csv').groupby('policy').npv.mean()
 for s in summary:
  s['exact_mean_npv']=exact[s['policy']];s['mc_minus_exact']=s['mean_npv']-s['exact_mean_npv']
  assert abs(s['mc_minus_exact'])<5*s['mc_se_npv']
 diff=details['Uncertainty PPO full']-details['Nominal PPO full'];se=diff.std(ddof=1)/np.sqrt(N)
 paired=pd.DataFrame([dict(n=N,mean_delta=diff.mean(),mc_se=se,mc_ci_low=diff.mean()-1.96*se,mc_ci_high=diff.mean()+1.96*se,exact_delta=exact['Uncertainty PPO full']-exact['Nominal PPO full'],probability_path_improved=np.mean(diff>1e-12),probability_path_worsened=np.mean(diff< -1e-12),probability_path_tied=np.mean(abs(diff)<=1e-12))])
 assert abs(paired.mean_delta.iloc[0]-paired.exact_delta.iloc[0])<5*se
 raw.update(scenario=scenario.astype(np.uint8),context=context.astype(np.uint8),seed_index=seedix.astype(np.uint8),random_seed=np.array(RNG_SEED),reserve=np.array(RESERVE),event_year=times)
 # Paired Monte Carlo intervals isolate sampling noise, not parameter uncertainty.
 delta_rows=[]
 for label,aa,bb in [
  ('funding_shortfall',raw['uncertainty_ppo_full_funding_requirement']>RESERVE+1e-10,raw['nominal_ppo_full_funding_requirement']>RESERVE+1e-10),
  ('negative_terminal_npv',details['Uncertainty PPO full']<0,details['Nominal PPO full']<0),
  ('positive_npv_and_shortfall',(raw['uncertainty_ppo_full_funding_requirement']>RESERVE+1e-10)&(details['Uncertainty PPO full']>0),(raw['nominal_ppo_full_funding_requirement']>RESERVE+1e-10)&(details['Nominal PPO full']>0))]:
  d=aa.astype(float)-bb.astype(float);se0=d.std(ddof=1)/np.sqrt(N)
  delta_rows.append(dict(metric=label,n=N,delta_probability=d.mean(),mc_se=se0,lo=d.mean()-1.96*se0,hi=d.mean()+1.96*se0))
 pd.DataFrame(delta_rows).to_csv(O/'paired_risk_differences.csv',index=False)
 (O/'protocol.json').write_text(json.dumps(dict(n=N,rng_seed=RNG_SEED,seeds=SEEDS,scenario_weights='uniform over 64 disjoint stress models',context_weights='uniform over 12 contexts',training_seed_weights='uniform over five paired frozen seeds',reserve=RESERVE,demand_steps=m.H,first_plot_paths=180,tail_fraction=.05,policy_comparison=list(controls),note='Within each draw, all policies receive the identical context/economic model/seed/demand path. Monte Carlo intervals quantify simulation sampling error only.'),indent=2),encoding='utf-8')
 # Preserve exact replay arrays in compressed form.
 np.savez_compressed(O/'paths_raw.npz',**raw)
 for name,data in [('risk_summary',summary),('path_quantiles',quantiles),('plot_paths',selected),('paired_comparison',paired)]:
  pd.DataFrame(data).to_csv(O/(name+'.csv'),index=False)
 print(pd.DataFrame(summary).to_string(index=False));print(paired.to_string(index=False))
if __name__=='__main__':main()
