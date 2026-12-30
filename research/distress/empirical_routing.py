"""Predeclared exploratory routing audit; frozen catchments and aggregate published counts only."""
from pathlib import Path
import pandas as pd,numpy as np, re,sys
from difflib import SequenceMatcher
BASE=Path(sys.argv[1])
P=Path('results/routing_empirical');P.mkdir(exist_ok=True,parents=True)
def norm(s):
 return re.sub(r'[^A-Z0-9]','',str(s).upper().replace('SAINT','ST'))
def match_score(a,b):return SequenceMatcher(None,norm(a),norm(b)).ratio()
panel=pd.read_csv('results/panel_clean.csv',dtype={'zip':str,'ccn':str}) if Path('results/panel_clean.csv').exists() else pd.read_csv(BASE.parent/'results/panel_clean.csv',dtype={'zip':str,'ccn':str})
c=pd.read_excel(BASE/'closures_download',dtype={'Zip':str}).rename(columns={'Zip':'zip','Closure Year':'year','Hospital':'name','State':'state','# of Beds':'beds','Complete Closure (0);\nConverted Closure (1)':'conversion'})
c['zip']=c.zip.str.extract(r'(\d{1,5})')[0].str.zfill(5);c['event_id']=np.arange(len(c))
c=c[c.year.between(2018,2022)&(c.conversion==0)&(c.beds>0)].copy()
raw=[]
for f in BASE.glob("cost_*.csv"):
 y=int(f.stem.split('_')[-1])
 if y<2015 or y>2022:continue
 cols=['Provider CCN','Hospital Name','Zip Code','State Code','CCN Facility Type','Provider Type','Fiscal Year End Date']
 d=pd.read_csv(f,usecols=cols,dtype=str).rename(columns=dict(zip(cols,['ccn','name','zip','state','type','pt','date'])))
 d['zip']=d.zip.str.extract(r'(\d{1,5})')[0].str.zfill(5)
 d['ccn']=d.ccn.str.zfill(6);d['year']=pd.to_datetime(d.date,errors='coerce').dt.year
 d=d[d.type.isin(['CAH','STH'])&(pd.to_numeric(d.pt,errors='coerce')==1)]
 raw.append(d)
raw=pd.concat(raw,ignore_index=True)
audit=[]
for e in c.itertuples():
 y=int(e.year)
 m=raw[(raw.year.between(y-3,y))&(raw.zip==e.zip)&(raw.state==e.state)].copy();m['score']=m.name.map(lambda s:match_score(s,e.name));m=m.sort_values(['score','year'],ascending=False).drop_duplicates('ccn')
 if len(m):m['score']=m.name.map(lambda s:match_score(s,e.name));m=m.sort_values(['score','ccn'],ascending=[False,True])
 # Conservative unique ZIP match with credible name; ambiguous matches only if high score and margin.
 accepted=bool(len(m) and ((len(m)==1 and m.iloc[0].score>=.55) or (len(m)>1 and m.iloc[0].score>=.65 and m.iloc[0].score-m.iloc[1].score>=.15)))
 audit.append(dict(event_id=e.event_id,year=y,event=e.name,zip=e.zip,state=e.state,pre_candidates=len(m),ccn=m.iloc[0].ccn if len(m) else '',provider=m.iloc[0]['name'] if len(m) else '',score=m.iloc[0].score if len(m) else np.nan,accepted=accepted))
a=pd.DataFrame(audit);a.to_csv(P/'closure_linkage.csv',index=False)
print(a.to_string(index=False))
# Pre-event geographic matches are audited; validate closed facility disappearance only after linking.
import zipfile,json,hashlib
with zipfile.ZipFile(BASE/'zcta.zip') as zf:
 g=pd.read_csv(zf.open(zf.namelist()[0]),sep='\t',dtype=str)
g.columns=g.columns.str.strip()
g=g.set_index('GEOID')[['INTPTLAT','INTPTLONG']].astype(float)
def miles(lat,lon,lat2,lon2):
 a,b,c,d=map(np.radians,[lat,lon,lat2,lon2])
 return 3958.8*2*np.arcsin(np.sqrt(np.clip(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2,0,1)))
# Load years, retain published numeric observations and counts of suppression, never infer individual cells.
hsa={}
diagnostics=[]
for f in sorted((BASE/'hsa').glob('hsa_*.csv')):
 y=int(f.stem.split('_')[-1])
 if y<2016:continue
 d=pd.read_csv(f,dtype=str,usecols=['MEDICARE_PROV_NUM','ZIP_CD_OF_RESIDENCE','TOTAL_CASES']).rename(columns={'MEDICARE_PROV_NUM':'ccn','ZIP_CD_OF_RESIDENCE':'zip','TOTAL_CASES':'cases'})
 d['ccn']=d.ccn.str.strip();d['zip']=d.zip.str.strip();d['cases']=pd.to_numeric(d.cases,errors='coerce')
 d=d[d.ccn.str.fullmatch('[0-9]{6}',na=False)&d.zip.str.fullmatch('[0-9]{5}',na=False)].copy()
 diagnostics.append(dict(year=y,rows=len(d),suppressed=d.cases.isna().sum(),published=d.cases.notna().sum(),provider_count=d.ccn.nunique(),published_cases=d.cases.sum()))
 # duplicate keys if any are combined without dropping censored records
 d['n_suppressed']=d.cases.isna().astype('int8');d['numeric_cases']=d.cases.fillna(0)
 hsa[y]=d.groupby(['ccn','zip'])[['numeric_cases','n_suppressed']].sum()
 print('loaded',y,len(hsa[y]),flush=True)
pd.DataFrame(diagnostics).to_csv(P/'coverage.csv',index=False)
# Fixed candidate set, pre-origin definitions, no model tuning based on post years.
def dense(y,ccns,zips):
 keys=pd.MultiIndex.from_product([ccns,zips],names=['ccn','zip'])
 d=hsa[y].reindex(keys,fill_value=0)
 return tuple(d[k].to_numpy().reshape(len(ccns),len(zips)) for k in ['numeric_cases','n_suppressed'])
scores=[];attr=[];rr=[];pre_routes=[];cohort_inputs=[]
for e in a[a.accepted].itertuples():
 y=e.year;pre=[y-2,y-1];post=[y+1,y+2]
 if not set(pre+post).issubset(hsa):continue
 # Require published origin >=11 in each full pre-event year; use intersection (nonsuppressed only).
 h0=hsa[pre[0]].loc[e.ccn] if e.ccn in hsa[pre[0]].index.get_level_values(0) else pd.DataFrame(columns=['numeric_cases','n_suppressed'])
 h1=hsa[pre[1]].loc[e.ccn] if e.ccn in hsa[pre[1]].index.get_level_values(0) else pd.DataFrame(columns=['numeric_cases','n_suppressed'])
 origin=h0.index[(h0.numeric_cases>=11)&(h0.n_suppressed==0)].intersection(h1.index[(h1.numeric_cases>=11)&(h1.n_suppressed==0)]).intersection(g.index)
 pre_total=float(h0.numeric_cases.sum()+h1.numeric_cases.sum())/2
 pp=[hsa[t].loc[e.ccn].numeric_cases.sum() if e.ccn in hsa[t].index.get_level_values(0) else 0 for t in post]
 post_total=np.mean(pp)
 ar=dict(event_id=e.event_id,event=e.event,year=y,ccn=e.ccn,pre_published_cases=pre_total,post_published_cases=post_total,origin_zips=len(origin),retained_origin_cases=float((h0.reindex(origin).numeric_cases+h1.reindex(origin).numeric_cases).sum()/2),status='')
 if pre_total<11 or len(origin)==0:ar['status']='no stable published catchment';attr.append(ar);continue
 if post_total>0.10*pre_total:ar['status']='post closure provider still reporting >10% pre volume';attr.append(ar);continue
 # Pre-only candidate geography, no post-presence filter. Geocoded acute providers both pre years.
 p0=panel[(panel.year==pre[0])&panel.lat.notna()].set_index('ccn')
 p1=panel[(panel.year==pre[1])&panel.lat.notna()].set_index('ccn')
 p=p1.loc[p1.index.intersection(p0.index)].drop(index=e.ccn,errors='ignore')
 if e.zip not in g.index:ar['status']='closure ZIP not geocoded';attr.append(ar);continue
 xy=g.loc[e.zip].to_numpy()
 p=p[miles(*xy,p.lat.to_numpy(),p.lon.to_numpy())<=100].sort_index()
 ccns=p.index.tolist();zips=list(origin)
 if len(ccns)<2:ar['status']='fewer than two eligible recipients';attr.append(ar);continue
 ar['status']='eligible';ar['recipients']=len(ccns);attr.append(ar)
 w=(h0.loc[origin].numeric_cases.to_numpy()+h1.loc[origin].numeric_cases.to_numpy())/2
 coords=g.loc[origin].to_numpy();dist=miles(p.lat.to_numpy()[:,None],p.lon.to_numpy()[:,None],coords[:,0][None,:],coords[:,1][None,:])
 near=(dist==dist.min(axis=0)[None,:]).astype(float);near/=near.sum(axis=0)
 grav=(dist+5)**-2;grav/=grav.sum(axis=0)
 v=[dense(t,ccns,zips) for t in pre+post]
 # published-only base; 0/5/10 sensitivity on *aggregate sums*, not reconstruction of censored cells.
 for fill in [0,5,10]:
  pre_ct=(v[0][0]+v[1][0])/2 + fill*(v[0][1]+v[1][1])/2
  post_ct=(v[2][0]+v[3][0])/2 + fill*(v[2][1]+v[3][1])/2
  share=np.divide(pre_ct,pre_ct.sum(axis=0),out=grav.copy(),where=pre_ct.sum(axis=0)>0)
  ref=(share@w)/w.sum();nd=(near@w)/w.sum();gd=(grav@w)/w.sum()
  gains=(post_ct-pre_ct).sum(axis=1)
  pred=np.array([ref,nd,gd])
  for i,ccn in enumerate(ccns):
   rr.append(dict(event_id=e.event_id,year=y,ccn=ccn,hospital=p.loc[ccn,'name'],fill=fill,pre_cases=pre_ct[i].sum(),post_cases=post_ct[i].sum(),net_cases=gains[i],pred_referral=ref[i],pred_nearest=nd[i],pred_gravity=gd[i],pre_suppressed=(v[0][1][i]+v[1][1][i]).sum(),post_suppressed=(v[2][1][i]+v[3][1][i]).sum()))
  gains_pos=np.maximum(gains,0);s=gains_pos.sum()
  top2=np.argsort(-ref,kind='stable')[:2]
  if fill==0:
   pre_routes.append(dict(event_id=e.event_id,year=y,ref_top2_share=ref[top2].sum(),ref_A_share=ref[top2[0]]/ref[top2].sum(),receiver_A=ccns[top2[0]],receiver_B=ccns[top2[1]],occ_A=p.loc[ccns[top2[0]],'occ'],occ_B=p.loc[ccns[top2[1]],'occ'],post_positive_gains_total=s,post_top2_captured=(gains_pos[top2].sum()/s if s>0 else np.nan),post_A_fraction_of_top2=(gains_pos[top2[0]]/gains_pos[top2].sum() if gains_pos[top2].sum()>0 else np.nan)))
  if s<=0:continue
  actual=gains_pos/s
  for label,q in zip(['referral','nearest','gravity'],pred):
   scores.append(dict(event_id=e.event_id,event=e.event,year=y,fill=fill,method=label,tv=np.abs(q-actual).sum()/2,top1_correct=float(np.argmax(q)==np.argmax(actual)),rank_spearman=pd.Series(q).corr(pd.Series(actual),method='spearman'),candidate_count=len(ccns),origin_zips=len(origin),retained_cases=w.sum(),net_counts=gains.sum(),positive_gains=s))
pd.DataFrame(attr).to_csv(P/'attrition.csv',index=False)
pd.DataFrame(rr).to_csv(P/'candidate_results.csv',index=False)
pd.DataFrame(pre_routes).to_csv(P/'pre_route_stress.csv',index=False)
sc=pd.DataFrame(scores);sc.to_csv(P/'event_scores.csv',index=False)
print(pd.DataFrame(attr).to_string(index=False));print(pd.DataFrame(pre_routes).to_string(index=False))
if len(sc):
 sm=sc.groupby(['fill','method']).agg(events=('event_id','size'),mean_tv=('tv','mean'),median_tv=('tv','median'),top1=('top1_correct','mean'),spearman=('rank_spearman','mean')).reset_index()
 sm.to_csv(P/'summary.csv',index=False);print(sm.to_string(index=False))
 # Paired event bootstrap, no extra data-dependent selection.
 rng=np.random.default_rng(20261230);bt=[]
 for fill,grp in sc.groupby('fill'):
  q=grp.pivot(index='event_id',columns='method',values='tv').dropna()
  for m in ['nearest','gravity']:
   delta=q.referral-q[m];b=rng.choice(delta,(10000,len(delta)),replace=True).mean(1)
   bt.append(dict(fill=fill,comparison='referral - '+m,events=len(delta),diff=delta.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975)))
 pd.DataFrame(bt).to_csv(P/'paired_bootstrap.csv',index=False);print(pd.DataFrame(bt).to_string(index=False))
