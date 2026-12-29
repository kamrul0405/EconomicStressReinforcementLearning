"""External capacity-scale stress test using independent NHS KH03 records.
This does not validate closure causality, patient routing, or financial coefficients.
All policies frozen from US-informed scenarios before transfer.
"""
from pathlib import Path
import numpy as np,pandas as pd
import closure_mdp_gpu as m
D=Path('data');O=Path('results')
keys=['Organisation_Code','Effective_Snapshot_Date']
def load(n,label):
 x=pd.read_csv(D/n,dtype={'Organisation_Code':str})
 x=x[x.Sector=='General & Acute'].copy()
 x['Effective_Snapshot_Date']=pd.to_datetime(x.Effective_Snapshot_Date,dayfirst=True,errors='coerce')
 x['Number_Of_Beds']=pd.to_numeric(x.Number_Of_Beds,errors='coerce')
 x=x[x.Organisation_Code.str.startswith('R',na=False)].dropna(subset=keys+['Number_Of_Beds'])
 # Duplicate keys must be identical; exclude conflicts instead of summation.
 z=x.groupby(keys).Number_Of_Beds.agg(['min','max'])
 return z[z['min']==z['max']]['min'].rename(label).reset_index()
a=load('nhs_available.csv','available');b=load('nhs_occupied.csv','occupied')
z=a.merge(b,on=keys,validate='1:1')
# The static all-years CSV ends in June 2024. Append official quarterly sheets
# from September 2024 to September 2026, checking published headings.
extra=[]
for fp in sorted(D.glob('nhs_*_q*.xlsx')):
    _,y,q=fp.stem.split('_');y=int(y);q=int(q[1:])
    x=pd.read_excel(fp,'NHS Trust by Sector',header=None)
    assert 'General & Acute' in str(x.iloc[14,7]) and 'General & Acute' in str(x.iloc[14,13]),fp.name
    assert 'Org Code' in str(x.iloc[14,4]),fp.name
    d=x.iloc[17:,[4,7,13]].copy()
    d.columns=['Organisation_Code','available','occupied']
    d=d[d.Organisation_Code.astype(str).str.startswith('R')]
    d['available']=pd.to_numeric(d.available,errors='coerce');d['occupied']=pd.to_numeric(d.occupied,errors='coerce')
    mo={1:6,2:9,3:12,4:3}[q]
    d['Effective_Snapshot_Date']=pd.Timestamp(y+(q==4),mo,1)+pd.offsets.MonthEnd(0)
    extra.append(d.dropna())
if extra:z=pd.concat([z,*extra],ignore_index=True).drop_duplicates(keys,keep='last')

z=z[(z.available>=20)&(z.occupied>=0)].copy()
z['occ']=z.occupied/z.available;z=z[z.occ.between(.01,1.1)]
z['year']=z.Effective_Snapshot_Date.dt.year;z['quarter']=z.Effective_Snapshot_Date.dt.quarter
recent=z[z.year.between(2023,2026)].copy()
# No weights refitted; external quantiles define replacement occupancy and workload scales only.
occ=recent.occ.quantile([.25,.75]).to_numpy()
prev=z[['Organisation_Code','year','quarter','occupied']].copy();prev.year+=1;prev=prev.rename(columns={'occupied':'prior_occupied'})
r=recent.merge(prev,on=['Organisation_Code','year','quarter'],how='inner')
r=r[(r.prior_occupied>=20)]
r['growth']=r.occupied/r.prior_occupied-1
pos=r[r.growth.between(0,1,inclusive='neither')];shock=np.array([0.,*pos.growth.quantile([.5,.9]).values])
z.to_csv(O/'nhs_beds_panel.csv',index=False)
print('NHS all',len(z),z.Organisation_Code.nunique(),z.Effective_Snapshot_Date.min(),z.Effective_Snapshot_Date.max())
print('recent',len(recent),recent.Organisation_Code.nunique(),'occupancy quartile',occ,'positive yoy growth',len(pos), 'magnitude',shock,flush=True)
US_PROFILE=m.profiles.copy();US_SHOCK=m.shock.copy();records=[]
for label in ['US original','NHS occupancy only','NHS workload scale only','NHS both']:
 m.profiles=np.array([(a,b) for a in occ for b in occ]) if label in ('NHS occupancy only','NHS both') else US_PROFILE
 m.shock=shock if label in ('NHS workload scale only','NHS both') else US_SHOCK
 tab=m.tables()
 for k in range(m.K):
    v,_,dp=m.bellman(k,tab=tab)
    for method,p,seed in [('Exact financial DP',dp,0),('No response',np.zeros_like(dp),0)]:
        q=m.exact(k,p,tab=tab);records.append([label,k,method,seed,*q])
    for seed in [21,42,63,84,105]:
     for masked in [0,1]:
        f=np.load(O/f'closure_ppo_{seed}_{masked}.npz');p=f['policy'][:,k]
        method='Frozen PPO masked' if masked else 'Frozen PPO full'
        q=m.exact(k,p,tab=tab);records.append([label,k,method,seed,*q])
x=pd.DataFrame(records,columns=['transfer','context','method','seed','npv','service','npv_A','npv_B','workload']);x['fulfilment']=x.service/x.workload;x.to_csv(O/'nhs_transfer.csv',index=False)
g=x.groupby(['transfer','method'])[['npv','fulfilment']].mean();g.to_csv(O/'nhs_transfer_summary.csv')
print(g.to_string(),flush=True)
import json
(O/'nhs_calibration.json').write_text(json.dumps(dict(all_rows=len(z),all_orgs=z.Organisation_Code.nunique(),first=str(z.Effective_Snapshot_Date.min().date()),last=str(z.Effective_Snapshot_Date.max().date()),recent_rows=len(recent),recent_orgs=recent.Organisation_Code.nunique(),occ=occ.tolist(),positive_yoy_rows=len(pos),shock=shock.tolist()),indent=2))
