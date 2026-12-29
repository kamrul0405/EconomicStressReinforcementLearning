from pathlib import Path
import pandas as pd,numpy as np,zipfile,re
O=Path('results');m=pd.read_csv(O/'matched_pairs.csv',dtype={'treated':str,'control':str});m['treated']=m.treated.str.zfill(6);m['control']=m.control.str.zfill(6)
rng=np.random.default_rng(172)
def summarise(d,metric):
 x=d.groupby('event_id')[metric].mean().dropna().values
 if not len(x):return [0,0,np.nan,np.nan,np.nan]
 return [len(d),len(x),x.mean(),*np.quantile(rng.choice(x,(3000,len(x)),replace=True).mean(1),[.025,.975])]
m['trend_adjusted_margin']=m.margin_DID-3*m.pretrend_margin_DID
m['trend_adjusted_volume']=m.vol_DID-3*m.pretrend_vol_DID
rows=[]
for s,d in [('all',m),('tight_pretrend',m[(abs(m.pretrend_margin_DID)<=5)&(abs(m.pretrend_vol_DID)<=15)]),('high_occ',m[m.t_occ>=.65]),('low_occ',m[m.t_occ<.65]),('early',m[m.cohort=='development']),('late',m[m.cohort=='holdout'])]:
 for k in ['margin_DID','vol_DID','trend_adjusted_margin','trend_adjusted_volume']:
    rows.append([s,k,*summarise(d,k)])
ss=pd.DataFrame(rows,columns=['subset','metric','pairs','events','mean','lo','hi']);ss.to_csv(O/'sensitivity.csv',index=False);print(ss.to_string(index=False),flush=True)
# Restrict quality comparisons to identical condition-specific measures, using
# non-overlapping periods entirely before and after the recorded closure month.
q=[]
for f in sorted(Path('data').glob('quality*.zip')):
 z=zipfile.ZipFile(f);year=int(f.stem.split('_')[1])
 for n in z.namelist():
    if not n.lower().endswith('.csv'):continue
    candidate=bool(re.search(r'(?i)(unplanned.*visits|complications.*deaths).*hospital.*\.csv$',n)) and 'PCH' not in n.upper()
    if year==2020:
        if n=='632h-zaca.csv':candidate=True
        else:
            try:
                a=pd.read_csv(z.open(n),encoding='latin1',dtype=str,nrows=4)
                candidate='Measure ID' in a and a['Measure ID'].str.startswith('MORT_30').any() and 'Facility ID' in a
            except:pass
    if not candidate:continue
    d=pd.read_csv(z.open(n),encoding='latin1',dtype=str)
    if not {'Measure ID','Facility ID','Score','Start Date','End Date'}.issubset(d.columns):continue
    d=d[d['Measure ID'].isin(['READM_30_HF','READM_30_PN','MORT_30_HF','MORT_30_PN'])].copy()
    d=d.rename(columns={'Facility ID':'ccn','Measure ID':'measure','Score':'score','Start Date':'start','End Date':'end'})
    d.ccn=d.ccn.str.zfill(6);d.score=pd.to_numeric(d.score,errors='coerce');d.start=pd.to_datetime(d.start,errors='coerce');d.end=pd.to_datetime(d.end,errors='coerce')
    q.append(d[['ccn','measure','score','start','end']].assign(snapshot=year))
q=pd.concat(q,ignore_index=True).dropna();print('quality numerical records',len(q), 'facilities',q.ccn.nunique(),flush=True);q.to_csv(O/'quality_measures.csv',index=False)
c=pd.read_excel('data/closures_download',engine='openpyxl');c=c[c['Closure Year'].between(2005,2026)].reset_index(drop=True)
pairs=[]
for a in m.itertuples():
 date=pd.to_datetime(f"{c.loc[a.event_id,'Closure Month']} 1 {a.year}",format="%B %d %Y",errors='coerce')
 if pd.isna(date):continue
 for metric in q.measure.unique():
    gg=q[(q.measure==metric)&q.ccn.isin([a.treated,a.control])]
    # Compare same dates for both hospitals; latest strictly pre, earliest strictly post.
    g=gg.pivot_table(index=['start','end'],columns='ccn',values='score',aggfunc='last')
    if not {a.treated,a.control}.issubset(g.columns):continue
    g=g[[a.treated,a.control]].dropna().reset_index()
    pre=g[g.end<date].sort_values('end').tail(1)
    post=g[g.start>date].sort_values('start').head(1)
    if pre.empty or post.empty:continue
    diff=(post[a.treated].iloc[0]-pre[a.treated].iloc[0])-(post[a.control].iloc[0]-pre[a.control].iloc[0])
    pairs.append(dict(event_id=a.event_id,treated=a.treated,control=a.control,metric=metric,change=diff,pre_end=pre.end.iloc[0],post_start=post.start.iloc[0]))
qs=pd.DataFrame(pairs);qs.to_csv(O/'quality_pairs.csv',index=False)
print('strict quality pairs',len(qs),flush=True)
if not qs.empty:
 for name,g in qs.groupby('metric'):print(name,summarise(g,'change'),flush=True)
