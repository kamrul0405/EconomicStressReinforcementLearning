"""Original-filing underwriting follow-up: after-capex cash conversion and reverse stress.
Illustrative financial diligence, not a transaction valuation, credit opinion, stock signal, or forecast
of actual facility availability. No data after the 2026Q3 issuer snapshot used in the reverse stress.
"""
from pathlib import Path
import json,gzip,sys
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parent
TICKERS=['HCA','UHS','THC','CYH']; O=ROOT/'results'/'underwriting';O.mkdir(exist_ok=True,parents=True)
# Note: HCA's incremental revolver availability excludes the reserve for its outstanding CP;
# remove that backed CP from current debt only in the dedicated-backstop honoured case.
SNAP={
'HCA':dict(cik=860730,accn='0001193125-26-437871',debt_tag='DebtCurrent',undrawn=2.226e9,cp_backstop=5.727e9,source='https://www.sec.gov/Archives/edgar/data/860730/000119312526437871/hca-20260930.htm'),
'UHS':dict(cik=352915,accn='0001193125-26-451866',debt_tag='LongTermDebtCurrent',undrawn=1.187e9,cp_backstop=0,source='https://www.sec.gov/Archives/edgar/data/352915/000119312526451866/uhs-20260930.htm'),
'THC':dict(cik=70318,accn='0000070318-26-000050',debt_tag='LongTermDebtAndCapitalLeaseObligationsCurrent',undrawn=1.900e9,cp_backstop=0,source='https://www.sec.gov/Archives/edgar/data/70318/000007031826000050/thc-20260930.htm'),
'CYH':dict(cik=1108109,accn='0001193125-26-437869',debt_tag='LongTermDebtAndCapitalLeaseObligationsCurrent',undrawn=.745e9,cp_backstop=0,source='https://www.sec.gov/Archives/edgar/data/1108109/000119312526437869/cyh-20260930.htm')}
BASE=['cash_current','cash_seasonal','cash_ttm','pretax_margin','revenue_yoy']
EXT=BASE+['labor_share','labor_yoy_change','capex_share','cash_volatility']
def load_panel():
 p=pd.read_csv(ROOT/'results/filing_forecast/quarterly_panel.csv')
 p['period']=pd.PeriodIndex(p.period,freq='Q')
 return p[p.ticker.isin(TICKERS)].set_index(['ticker','period']).sort_index()
def readfact(folder,t,tag):
 f=folder/f'{t}.json'; raw=f.read_bytes() if f.exists() else gzip.decompress((folder/f'{t}.json.gz').read_bytes());j=json.loads(raw)
 facts=j['facts']['us-gaap'][tag]['units']['USD']
 rows=[a for a in facts if a.get('end')=='2026-09-30' and a.get('accn')==SNAP[t]['accn'] and a.get('form')=='10-Q' and 'start' not in a]
 assert len(rows)>=1 and len({a['val'] for a in rows})==1,(t,tag,rows)
 return rows[0]['val'],rows[0]['filed']
def reverse_stress(p,folder):
 rows=[];grid=[]
 for t in TICKERS:
  ttm=p.loc[(t,slice(pd.Period('2025Q4'),pd.Period('2026Q3'))),:]
  assert len(ttm)==4 and ttm[['rev','ocf','capex']].notna().all().all()
  rev,ocf,cx=ttm[['rev','ocf','capex']].sum().to_numpy()
  cash,date=readfact(folder,t,'CashAndCashEquivalentsAtCarryingValue');debt,date2=readfact(folder,t,SNAP[t]['debt_tag']);assert date==date2
  cap=SNAP[t]['undrawn'];cp=SNAP[t]['cp_backstop'];assert debt>=cp and ocf>0
  # All numbers in USD billions; original source is US dollars.
  rev,ocf,cx,cash,debt,cap,cp=np.array([rev,ocf,cx,cash,debt,cap,cp])/1e9
  base=ocf-cx
  rows.append(dict(ticker=t,filing_date=date,revenue_ttm_bn=rev,ocf_ttm_bn=ocf,capex_ttm_bn=cx,after_capex_bn=base,after_capex_margin=100*base/rev,capex_coverage=ocf/cx,ocf_decline_to_erase_after_capex=100*(1-cx/ocf),cash_bn=cash,current_debt_proxy_bn=debt,available_facility_bn=cap,cp_reserved_backstop_bn=cp,source_url=SNAP[t]['source'],debt_tag=SNAP[t]['debt_tag']))
  for stress in np.arange(0,.51,.10):
   for over in np.arange(0,.31,.10):
    for draw in [0,.5,1.]:
     for case in ['dedicated_CP_backstop_honoured','no_CP_roll_or_backstop']:
      # Case 2 only enumerated with no other facility; do not double-count reserved CP.
      if case=='no_CP_roll_or_backstop' and draw!=0:continue
      cash_flow=ocf*(1-stress)-cx*(1+over)
      debt_use=debt-cp if case=='dedicated_CP_backstop_honoured' else debt
      headroom=cash+cash_flow+draw*cap-debt_use
      grid.append(dict(ticker=t,ocf_haircut=round(stress,2),capex_uplift=round(over,2),facility_fraction=draw,case=case,internal_cash_after_capex_bn=cash_flow,current_debt_proxy_use_bn=debt_use,illustrative_residual_bn=headroom))
 snap=pd.DataFrame(rows);stress=pd.DataFrame(grid)
 thresholds=[]
 for a in snap.itertuples():
  for frac in [0,.5,1]:
   for over in [0,.2]:
    for excluded in ([0,.540] if a.ticker=='THC' else [0]):
     adjusted=a.ocf_ttm_bn-excluded
     # Break-even haircut conditional on the selected disclosed cash-flow base.
     # May lie outside [0,1]; that is informative but not an actual probability.
     d=a.current_debt_proxy_bn-a.cp_reserved_backstop_bn
     h=(a.cash_bn+adjusted-a.capex_ttm_bn*(1+over)+frac*a.available_facility_bn-d)/adjusted
     stressed=a.cash_bn+.7*adjusted-1.2*a.capex_ttm_bn+frac*a.available_facility_bn-d
     thresholds.append(dict(ticker=a.ticker,facility_fraction=frac,capex_uplift=over,excluded_disclosed_receipt_bn=excluded,breakeven_ocf_haircut=h,recomputed_30_20_residual_bn=stressed))
 return snap,stress,pd.DataFrame(thresholds)
def make_features(p):
 rows=[]
 for (t,q),r in p.iterrows():
  qs=[q-3,q-2,q-1,q]
  keys=[(t,k) for k in qs+[q-4,q+1]]
  if not all(k in p.index for k in keys):continue
  hist=p.loc[[(t,k) for k in qs]];last=p.loc[(t,q-4)];season=p.loc[(t,q-3)];z=p.loc[(t,q+1)]
  if any(a.available>r.available for a in [last,season]) or (hist.available>r.available).any() or z.available<=r.available:continue
  if hist[['rev','ocf','capex']].isna().any().any():continue
  if any(not np.isfinite(v) for v in [r.pretax,r.labor,last.labor,last.rev,z.ocf,z.capex,z.rev]) or min(hist.rev.min(),last.rev,z.rev)<=0:continue
  cf=lambda a:100*(a.ocf-a.capex)/a.rev
  row=dict(ticker=t,origin=str(q),target=str(q+1),origin_filed=r.available,target_filed=z.available,actual=cf(z),cash_current=cf(r),cash_seasonal=cf(season),cash_ttm=100*(hist.ocf-hist.capex).sum()/hist.rev.sum(),pretax_margin=100*r.pretax/r.rev,revenue_yoy=100*(r.rev/last.rev-1),labor_share=100*r.labor/r.rev,labor_yoy_change=100*(r.labor/r.rev-last.labor/last.rev),capex_share=100*r.capex/r.rev,cash_volatility=cf(hist).std(ddof=1))
  rows.append(row)
 return pd.DataFrame(rows).dropna()
def forecast(f):
 out=[]
 for _,r in f[f.target>='2023Q1'].iterrows():
  tr=f[(f.target_filed<r.origin_filed)&(f.target<r.target)]
  if len(tr)<30:continue
  preds={'seasonal':r.cash_seasonal,'last_quarter':r.cash_current,'ttm_average':r.cash_ttm}
  for label,cols in [('cash_baseline',BASE),('operations_extended',EXT)]:
   x=pd.concat([tr[cols],pd.get_dummies(tr.ticker).reindex(columns=TICKERS,fill_value=False).astype(float)],axis=1)
   new=pd.DataFrame([{**{k:r[k] for k in cols},**{t:float(r.ticker==t) for t in TICKERS}}])
   preds[label]=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x,tr.actual).predict(new[x.columns])[0]
  for name,v in preds.items():out.append(dict(ticker=r.ticker,origin=r.origin,target=r.target,origin_filed=r.origin_filed,target_filed=r.target_filed,training_n=len(tr),method=name,actual=r.actual,pred=v,error=abs(v-r.actual)))
 d=pd.DataFrame(out);assert (d.origin_filed<d.target_filed).all() and (d.groupby(['ticker','target']).size()==5).all()
 ret=[]
 for cohort,g in [('all',d),*list(d.groupby('ticker'))]:
  for name,h in g.groupby('method'):
   ret.append(dict(cohort=cohort,method=name,n=len(h),mae=h.error.mean(),rmse=np.sqrt(np.mean((h.pred-h.actual)**2))))
 a=d.pivot(index=['ticker','target'],columns='method',values='error').reset_index()
 a['delta']=a.operations_extended-a.cash_baseline
 quarters=[g.delta.to_numpy() for _,g in a.groupby('target')]
 rng=np.random.default_rng(20261230);b=np.array([np.concatenate([quarters[i] for i in rng.integers(len(quarters),size=len(quarters))]).mean() for _ in range(10000)])
 return d,pd.DataFrame(ret),pd.DataFrame([dict(n=len(a),quarters=len(quarters),delta_mae=a.delta.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975))])
def main(folder):
 # design fixed before reading test outputs; target after-capex cash share, not securities returns
 p=load_panel();snapshot,grid,thresholds=reverse_stress(p,folder);f=make_features(p);d,s,b=forecast(f)
 for n,z in [('reported_snapshot',snapshot),('reverse_stress_grid',grid),('break_even_thresholds',thresholds),('feature_panel',f),('cash_forecast_predictions',d),('cash_forecast_summary',s),('paired_cash_bootstrap',b)]:z.to_csv(O/(n+'.csv'),index=False)
 print(thresholds[(thresholds.facility_fraction==0)&(thresholds.capex_uplift==.2)].to_string(index=False));print(snapshot.drop(columns=['source_url','debt_tag']).to_string(index=False));print(grid[(grid.ocf_haircut==.3)&(grid.capex_uplift==.2)&(grid.case=='dedicated_CP_backstop_honoured')].to_string(index=False));print(s.to_string(index=False));print(b.to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
