from pathlib import Path
import pandas as pd, numpy as np, zipfile, re, json
from scipy.optimize import linear_sum_assignment
D=Path('data')
O=Path('results');O.mkdir(exist_ok=True)
z=zipfile.ZipFile(D/'zcta.zip')
geo=pd.read_csv(z.open(z.namelist()[0]),sep='\t',dtype=str);geo.columns=geo.columns.str.strip()
geo=geo.assign(zip=geo.GEOID.str.zfill(5),lat=pd.to_numeric(geo.INTPTLAT),lon=pd.to_numeric(geo.INTPTLONG))[['zip','lat','lon']]
c=pd.read_excel(D/'closures_download',engine='openpyxl',dtype={'Zip':str}).rename(columns={'Zip':'zip','Closure Year':'evyear','Hospital':'event','State':'state','# of Beds':'evbeds'})
c=c[c.evyear.between(2005,2026)].copy();c['zip']=c.zip.str.extract(r'(\d{1,5})')[0].str.zfill(5);c=c.merge(geo,on='zip',how='left');c['id']=range(len(c));print('Closure geocoded',c.lat.notna().sum(),'/',len(c),flush=True)
cols={'Provider CCN':'ccn','Hospital Name':'name','Zip Code':'zip','State Code':'state','CCN Facility Type':'type','Provider Type':'pt','Fiscal Year Begin Date':'begin','Fiscal Year End Date':'end','Number of Beds':'beds','Total Bed Days Available':'available','Total Days (V + XVIII + XIX + Unknown)':'days','Total Discharges (V + XVIII + XIX + Unknown)':'discharges','Net Patient Revenue':'rev','Net Income from Service to Patients':'op','Less Total Operating Expense':'opex','FTE - Employees on Payroll':'fte','Contract Labor: Direct Patient Care':'contract','Total Fixed Assets':'assets','Total Current Assets':'current_assets','Total Current Liabilities':'current_liab'}
pan=[]
for f in sorted(D.glob('cost_*.csv')):
    d=pd.read_csv(f,dtype={'Provider CCN':str,'Zip Code':str},usecols=list(cols)).rename(columns=cols)
    d=d[d.type.isin(['STH','CAH']) & (pd.to_numeric(d.pt,errors='coerce')==1)].copy()
    d['ccn']=d.ccn.str.zfill(6);d['zip']=d.zip.str.extract(r'(\d{1,5})')[0].str.zfill(5)
    for k in ['begin','end']:d[k]=pd.to_datetime(d[k],errors='coerce')
    d['duration']=(d.end-d.begin).dt.days+1;d['year']=d.end.dt.year
    for k in ['beds','available','days','discharges','rev','op','opex','fte','contract','assets','current_assets','current_liab']:
        d[k]=pd.to_numeric(d[k],errors='coerce')
    d=d[d.duration.between(330,400)&(d.beds>0)&(d.available>0)&(d.discharges>0)&(d.rev>1e6)].copy()
    d['occ']=d.days/d.available;d['margin']=d.op/d.rev
    d=d[d.occ.between(0,1.1)&d.margin.between(-1,1)].copy()
    for k in ['rev','op','opex','discharges','days','contract']:d[k]=d[k]*365/d.duration
    d['date_closeness']=abs(d.duration-365)
    pan.append(d)
p=pd.concat(pan,ignore_index=True).sort_values(['ccn','year','date_closeness','end'],ascending=[True,True,True,False]).drop_duplicates(['ccn','year'])
p=p.merge(geo,on='zip',how='left');print('panel',p.shape,'year',p.year.min(),p.year.max(),'unique',p.ccn.nunique(),'geo',p.lat.notna().sum(),flush=True)
p.to_csv(O/'panel_clean.csv',index=False)
def miles(lat,lon,lat2,lon2):
    a,b,c,d=np.radians([lat,lon,lat2,lon2]) if np.ndim(lat2)==0 else (np.radians(lat),np.radians(lon),np.radians(lat2),np.radians(lon2))
    return 3958.8*2*np.arcsin(np.sqrt(np.clip(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2,0,1)))
def prepare(y):
    b=p[p.year==y-1].copy().set_index('ccn')
    pre=p[p.year==y-2].set_index('ccn')[['margin','discharges']].rename(columns={'margin':'pre_margin','discharges':'pre_dis'})
    fut=p[p.year==y+2].set_index('ccn')[['margin','rev','op','discharges','occ','beds','fte','contract','assets']].add_prefix('post_')
    # Pre-only features. Follow-up presence used only to form descriptive complete-case sample.
    b=b.join(pre).join(fut);b['trend_margin']=b.margin-b.pre_margin;b['trend_vol']=np.log(b.discharges/b.pre_dis)
    b['log_beds']=np.log(b.beds);b['log_vol']=np.log(b.discharges);b['log_rev']=np.log(b.rev)
    return b
features=['log_beds','log_vol','log_rev','occ','margin','trend_margin','trend_vol']
pairs=[]; attr=[]
for e in c[c.evyear.between(2013,2022)&c.lat.notna()].itertuples():
    y=int(e.evyear);b=prepare(y);b=b[b.lat.notna()&b[features].notna().all(axis=1)].copy()
    b['dist']=miles(e.lat,e.lon,b.lat.to_numpy(),b.lon.to_numpy())
    # Exclude multiple nearby closures in event window.
    nearby=c[c.evyear.between(y-2,y+2)&(c.id!=e.id)&c.lat.notna()]
    clean=np.ones(len(b),bool)
    for q in nearby.itertuples():clean &= miles(q.lat,q.lon,b.lat.to_numpy(),b.lon.to_numpy())>25
    b=b[clean]
    tr=b[(b.dist>0)&(b.dist<=25)&(b.zip!=e.zip)]
    co=b[(b.state==e.state)&b.dist.between(50,100)]
    attr.append([e.id,e.event,y,len(tr),int(tr.post_margin.notna().sum()),len(co),int(co.post_margin.notna().sum())])
    tr=tr[tr.post_margin.notna()];co=co[co.post_margin.notna()]
    if tr.empty or co.empty: continue
    # Standardise against the pre-period eligible state + near hospitals.
    scales=pd.concat([tr[features],co[features]]).std().replace(0,1).fillna(1).values
    diff=(tr[features].values[:,None,:]-co[features].values[None,:,:])/scales
    dist=np.sqrt(np.sum(diff**2,axis=-1))/np.sqrt(len(features))
    feasible=(tr.type.values[:,None]==co.type.values[None,:])&(dist<=1.5)
    # Dummy columns preserve unmatched treated rather than forcing invalid pairs.
    costs=np.hstack([np.where(feasible,dist,1e6),np.ones((len(tr),len(tr)))*2])
    ii,jj=linear_sum_assignment(costs)
    for i,j in zip(ii,jj):
        if j>=len(co) or not feasible[i,j]:continue
        a,b=tr.iloc[i],co.iloc[j]
        rec=dict(event_id=e.id,event=e.event,year=y,type=a.type,treated=tr.index[i],control=co.index[j],distance=a.dist,control_distance=b.dist,match_distance=dist[i,j],cohort='development' if y<=2017 else 'holdout')
        for k in ['margin','rev','op','discharges','occ','beds','fte','contract','assets','trend_margin','trend_vol']:
            rec['t_'+k]=a[k];rec['c_'+k]=b[k]
        for k in ['margin','rev','op','discharges','occ','beds','fte','contract','assets']:
            rec['t_post_'+k]=a['post_'+k];rec['c_post_'+k]=b['post_'+k]
        rec['margin_DID']=100*((a.post_margin-a.margin)-(b.post_margin-b.margin))
        rec['vol_DID']=100*(np.log(a.post_discharges/a.discharges)-np.log(b.post_discharges/b.discharges))
        rec['revenue_DID']=100*(np.log(a.post_rev/a.rev)-np.log(b.post_rev/b.rev))
        rec['pretrend_margin_DID']=100*(a.trend_margin-b.trend_margin)
        rec['pretrend_vol_DID']=100*(a.trend_vol-b.trend_vol)
        rec['op_profit_DID_normalised']=100*((a.post_op-a.op)/a.rev-(b.post_op-b.op)/b.rev)
        pairs.append(rec)
a=pd.DataFrame(attr,columns=['event_id','name','year','treated_base','treated_followup','controls_base','controls_followup']);a.to_csv(O/'attrition.csv',index=False)
r=pd.DataFrame(pairs);r=r.replace([np.inf,-np.inf],np.nan);r.to_csv(O/'matched_pairs.csv',index=False)
print('Events, treated, followup',a.shape[0],a.treated_base.sum(),a.treated_followup.sum(),'pairs',len(r),'events matched',r.event_id.nunique(),flush=True)
print('Distinct treated/control',r.treated.nunique(),r.control.nunique(),flush=True)
rng=np.random.default_rng(167)
metrics=['margin_DID','vol_DID','revenue_DID','pretrend_margin_DID','pretrend_vol_DID','op_profit_DID_normalised']
rows=[]
for label,sub in [('all',r),*list(r.groupby('cohort'))]:
    group=sub.groupby('event_id')[metrics].mean()
    for m in metrics:
        x=group[m].dropna().values;lo,hi=np.quantile(rng.choice(x,(5000,len(x)),replace=True).mean(1),[.025,.975]);rows.append([label,m,len(x),len(sub),x.mean(),lo,hi])
    print(label,len(sub),'events',len(group),'divergence fraction',((sub.vol_DID>0)&(sub.margin_DID<0)).mean(),flush=True)
summary=pd.DataFrame(rows,columns=['cohort','metric','events','pairs','mean','lo','hi']);summary.to_csv(O/'matched_summary.csv',index=False);print(summary.to_string(index=False),flush=True)
