import numpy as np,pandas as pd,json
import closure_mdp_gpu as m
from pathlib import Path
from scipy.stats import t
O=Path('results')
dq=pd.read_csv(O/'closure_mdp_results.csv');pp=pd.read_csv(O/'closure_ppo_results.csv')
for seed in [21,42,63,84,105]:
 f=np.load(O/f'closure_q_seed_{seed}.npz')
 for masked in [False,True]:
    p=m.pol(f['q1_masked'] if masked else f['q1'],f['q2_masked'] if masked else f['q2'],masked)
    name='Double Q capacity-masked' if masked else 'Double Q full'
    x=dq[(dq.policy==name)&(dq.seed==seed)].sort_values('context')
    np.testing.assert_allclose(np.stack([m.exact(k,p[:,k]) for k in range(m.K)]),x[['npv','pv_service','npv_A','npv_B','pv_workload']].values,atol=1e-9)
    f2=np.load(O/f'closure_ppo_{seed}_{int(masked)}.npz')
    mask=m.mask_mask if masked else m.state_mask
    p2=np.argmax(np.where(mask,f2['logits'],-np.inf),axis=1)
    if masked:p2=p2[m.mask_index]
    p2=p2.reshape(m.H,m.K,m.A,m.R)
    np.testing.assert_array_equal(p2,f2['policy'])
    name='PPO capacity-masked' if masked else 'PPO full'
    x=pp[(pp.policy==name)&(pp.seed==seed)].sort_values('context')
    np.testing.assert_allclose(np.stack([m.exact(k,p2[:,k]) for k in range(m.K)]),x[['npv','pv_service','npv_A','npv_B','pv_workload']].values,atol=1e-9)
# exact DP Bellman and financial attribution identity, all learned values <= oracle
for k in range(m.K):
 v,_,p=m.bellman(k);q=m.exact(k,p)
 np.testing.assert_allclose(v[0,m.EMPTY,2],q[0],atol=1e-10)
 assert pp[pp.context==k].npv.max()<=q[0]+1e-10
 assert dq[dq.context==k].npv.max()<=q[0]+1e-10
z=pd.concat([dq,pp]);g=z.groupby(['seed','policy'])[['npv','fulfilment']].mean().reset_index()
pivot=g.pivot(index='seed',columns='policy',values='npv');delta=(pivot['PPO full']-pivot['PPO capacity-masked']).dropna()
ci=delta.mean()+np.array([-1,1])*t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
print('PPO paired delta',delta.to_list(),delta.mean(),ci,'relative',delta.mean()/pivot['PPO capacity-masked'].mean(),flush=True)
s=pd.read_csv(O/'closure_mdp_sensitivity.csv')
print('Sensitivity scenarios',len(s),'negative static',(s.no_response_npv<0).sum(),'positive optimal',(s.optimal_npv>0).sum(),'rescued',((s.no_response_npv<0)&(s.optimal_npv>=0)).sum(),flush=True)
print(s.groupby('context').agg(negative_static=('no_response_npv',lambda x:(x<0).sum()),positive_opt=('optimal_npv',lambda x:(x>0).sum()),mean_flex=('flexibility_value','mean')).to_string())
r=g.groupby('policy')[['npv','fulfilment']].mean();print(r)
print('Full PPO ratio DP',r.loc['PPO full','npv']/r.loc['Exact financial DP','npv'])
print('All 20 learned policies and DP independently recomputed from saved weights/logits and checked against reported results.')

