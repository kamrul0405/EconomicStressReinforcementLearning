"""Offline replay of UK external transfer and recalibrated PPO policies."""
from pathlib import Path
import json,pandas as pd,numpy as np
import closure_mdp_gpu as m
O=Path('results');c=json.loads((O/'nhs_calibration.json').read_text())
frozen=pd.read_csv(O/'nhs_transfer.csv');new=pd.read_csv(O/'nhs_retrained'/'closure_ppo_results.csv')
usprof=m.profiles.copy();usshock=m.shock.copy()
for label in frozen.transfer.unique():
    m.profiles=np.array([(a,b) for a in c['occ'] for b in c['occ']]) if label in ['NHS occupancy only','NHS both'] else usprof
    m.shock=np.array(c['shock']) if label in ['NHS workload scale only','NHS both'] else usshock
    tab=m.tables()
    for row in frozen[frozen.transfer==label].itertuples():
        if row.seed==0:
            p=m.bellman(row.context,tab=tab)[2]
            if row.method=='No response':p=np.zeros_like(p)
        else:
            mask=int(row.method=='Frozen PPO masked')
            z=np.load(O/f'closure_ppo_{row.seed}_{mask}.npz');p=z['policy'][:,row.context]
        np.testing.assert_allclose(m.exact(row.context,p,tab=tab),[row.npv,row.service,row.npv_A,row.npv_B,row.workload],atol=1e-9)
m.profiles=np.array([(a,b) for a in c['occ'] for b in c['occ']]);m.shock=np.array(c['shock'])
tab=m.tables()
for row in new.itertuples():
    mask=int(row.policy=='PPO capacity-masked');f=np.load(O/'nhs_retrained'/f'closure_ppo_{row.seed}_{mask}.npz')
    logits=f['logits'];p=np.argmax(np.where(m.mask_mask if mask else m.state_mask,logits,-np.inf),axis=1)
    if mask:p=p[m.mask_index]
    p=p.reshape(m.H,m.K,m.A,m.R)
    np.testing.assert_array_equal(p,f['policy'])
    np.testing.assert_allclose(m.exact(row.context,p[:,row.context],tab=tab),[row.npv,row.pv_service,row.npv_A,row.npv_B,row.pv_workload],atol=1e-9)
print("All frozen international transfer and ten recalibrated policies independently verified.")
