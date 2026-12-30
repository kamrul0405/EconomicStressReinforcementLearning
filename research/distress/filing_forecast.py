"""Vintage-restricted, next-quarter pretax margin test; no price or consensus data."""
from pathlib import Path
import hashlib,json,sys,gzip
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT=Path(__file__).resolve().parent
TICKERS={'HCA':860730,'UHS':352915,'THC':70318,'CYH':1108109,'ARDT':1756655}
REV={
'HCA':['Revenues','RevenueFromContractWithCustomerIncludingAssessedTax','HealthCareOrganizationPatientServiceRevenueLessProvisionForBadDebts'],
'UHS':['RevenueFromContractWithCustomerExcludingAssessedTax','SalesRevenueNet','HealthCareOrganizationRevenue'],
'THC':['RevenueFromContractWithCustomerExcludingAssessedTax','Revenues','HealthCareOrganizationRevenueNetOfPatientServiceRevenueProvisions'],
'CYH':['Revenues','HealthCareOrganizationRevenueNetOfPatientServiceRevenueProvisions'],
'ARDT':['Revenues']}
FIELDS={'pretax':['IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest'],
 'labor':['LaborAndRelatedExpense'],'capex':['PaymentsToAcquirePropertyPlantAndEquipment'],
 'ocf':['NetCashProvidedByUsedInOperatingActivities']}
# Restrict facts to original, non-amended periodic filings for the current reporting period.
# For annual fourth quarter use full year less first nine months as originally reported.
def data_from_facts(folder):
 rows=[];audit=[];manifest=[]
 for ticker,cik in TICKERS.items():
  f=folder/f'{ticker}.json'; raw=f.read_bytes() if f.exists() else gzip.decompress((folder/f'{ticker}.json.gz').read_bytes()); d=json.loads(raw);assert int(d['cik'])==cik
  manifest.append(dict(ticker=ticker,cik=cik,sha256=hashlib.sha256(raw).hexdigest(),url=f'https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010}.json'))
  facts=d['facts']['us-gaap']
  tags={'rev':REV[ticker],**FIELDS}
  def choose(field,start,end):
   opts=[]
   for rank,tag in enumerate(tags[field]):
    for x in facts.get(tag,{}).get('units',{}).get('USD',[]):
     if x.get('start')!=start or x.get('end')!=end or x.get('form') not in ('10-K','10-Q'):continue
     lag=(pd.Timestamp(x['filed'])-pd.Timestamp(end)).days
     if 0<lag<=120 and x['filed']<='2026-12-30':
      opts.append((x['filed'],rank,x['accn'],tag,x))
   if not opts:return None
   date,_,acc,tag,x=min(opts,key=lambda a:a[:4]);return (x['val'],date,acc,tag,start,end)
  for per in pd.period_range('2015Q1','2026Q3',freq='Q'):
   end=str(per.end_time.date());start=str(per.start_time.date());ys=f'{per.year}-01-01'
   row={'ticker':ticker,'period':str(per)}; dates=[]
   for field in tags:
    # Cash flow is year-to-date, and Q4 income statement often only full-year.
    if field in ('capex','ocf') or per.quarter==4:
     a=choose(field,ys,end)
     b=choose(field,ys,str((per-1).end_time.date())) if per.quarter>1 else None
     if a and (per.quarter==1 or b):
      v=a[0]-(b[0] if b else 0); parts=[(1,a)]+([(-1,b)] if b else [])
     else:continue
    else:
     a=choose(field,start,end)
     if not a:continue
     v=a[0];parts=[(1,a)]
    row[field]=v
    for sign,part in parts:
     val,date,acc,tag,s,e=part
     dates.append(date);audit.append(dict(ticker=ticker,period=str(per),field=field,sign=sign,value=val,filed=date,accession=acc,tag=tag,start=s,end=e,url=f'https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace("-","")}/'))
   if dates:row['available']=max(dates);rows.append(row)
 return pd.DataFrame(rows),pd.DataFrame(audit),pd.DataFrame(manifest)
BASE=['margin','margin_season','margin_yoy','margin_change','revenue_yoy']
EXT=BASE+['labor_share','labor_yoy','capex_share','ocf_share','cash_after_capex_share']
def features(panel):
 p=panel.copy();p['period']=pd.PeriodIndex(p.period,freq='Q');p=p.set_index(['ticker','period'])
 rows=[]
 for (t,q),r in p.iterrows():
  if not all((t,k) in p.index for k in (q-1,q-4,q-3,q+1)):continue
  prev,ly,season,z=(p.loc[(t,k)] for k in (q-1,q-4,q-3,q+1))
  if any(a.available>r.available for a in (prev,ly,season)) or z.available<=r.available:continue
  if any(not np.isfinite(a.rev) or a.rev<=0 for a in (r,prev,ly,season,z)):continue
  margin=lambda a:100*a.pretax/a.rev
  row=dict(ticker=t,origin=str(q),target=str(q+1),origin_filed=r.available,target_filed=z.available,actual=margin(z),margin=margin(r),margin_season=margin(season),margin_yoy=margin(r)-margin(ly),margin_change=margin(r)-margin(prev),revenue_yoy=100*(r.rev/ly.rev-1),labor_share=100*r.labor/r.rev,labor_yoy=100*(r.labor/r.rev-ly.labor/ly.rev),capex_share=100*r.capex/r.rev,ocf_share=100*r.ocf/r.rev,cash_after_capex_share=100*(r.ocf-r.capex)/r.rev)
  rows.append(row)
 return pd.DataFrame(rows).dropna(subset=['actual']+EXT)
def evaluate(f):
 out=[]
 # Fixed expanding training, each training target must already have been filed.
 for _,r in f[f.target>='2023Q1'].iterrows():
  tr=f[(f.target_filed<r.origin_filed)&(f.target<r.target)]
  if len(tr)<30:continue
  preds={'last_quarter':r.margin,'same_quarter_last_year':r.margin_season}
  for model,cols in [('financial_baseline',BASE),('operations_extended',EXT)]:
   # Fixed ridge penalty, no holdout tuning. Firm effects represented by dummies.
   x=pd.concat([tr[cols],pd.get_dummies(tr.ticker).reindex(columns=list(TICKERS),fill_value=False).astype(float)],axis=1)
   z=pd.DataFrame([{**{k:r[k] for k in cols},**{t:float(r.ticker==t) for t in TICKERS}}])
   pred=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x,tr.actual).predict(z[x.columns])[0]
   preds[model]=pred
  for k,v in preds.items():out.append(dict(ticker=r.ticker,origin=r.origin,target=r.target,origin_filed=r.origin_filed,target_filed=r.target_filed,training_n=len(tr),method=k,actual=r.actual,pred=v,abs_error=abs(v-r.actual)))
 return pd.DataFrame(out)
def summarize(pr):
 rows=[]
 for (cohort,g) in [('all',pr),*list(pr.groupby('ticker'))]:
  for method,h in g.groupby('method'):
   rows.append(dict(cohort=cohort,method=method,n=len(h),mae=h.abs_error.mean(),rmse=np.sqrt(np.mean((h.pred-h.actual)**2))))
 # Resample target calendar quarters, preserving shared shocks among issuers.
 e=pr.pivot(index=['ticker','target'],columns='method',values='abs_error').reset_index()
 e['diff']=e.operations_extended-e.financial_baseline
 quarters=[g['diff'].to_numpy() for _,g in e.groupby('target')]; rng=np.random.default_rng(2026)
 boot=np.array([np.concatenate([quarters[i] for i in rng.integers(len(quarters),size=len(quarters))]).mean() for _ in range(10000)])
 return pd.DataFrame(rows),pd.DataFrame([dict(n=len(e),quarters=len(quarters),extended_minus_baseline=e['diff'].mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975))])
def main(folder,out):
 out.mkdir(exist_ok=True,parents=True);p,a,m=data_from_facts(folder);f=features(p);pred=evaluate(f);s,b=summarize(pred)
 assert (pred.origin_filed<pred.target_filed).all()
 assert not pred.duplicated(['ticker','target','method']).any()
 assert (pred.groupby(['ticker','target']).size()==4).all()
 assert (pd.to_datetime(a.filed)>pd.to_datetime(a.end)).all()
 recon=a.assign(signed=a.sign*a.value).groupby(['ticker','period','field']).signed.sum()
 for (ticker,period,field),v in recon.items():
  assert p[(p.ticker==ticker)&(p.period==period)][field].iloc[0]==v
 for name,d in [('quarterly_panel',p),('filing_audit',a),('source_manifest',m),('feature_panel',f),('predictions',pred),('metrics',s),('paired_bootstrap',b)]:d.to_csv(out/f'{name}.csv',index=False)
 print(p.groupby('ticker').count());print(f.groupby('ticker').size());print(s.to_string(index=False));print(b.to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results'/'filing_forecast')

