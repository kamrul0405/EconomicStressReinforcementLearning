"""Post-hoc investment-oriented accounting and pre-event forecast checks.

Unit-intensity figures divide whole-hospital accounts by inpatient discharges:
not payment rates, unit cost, or patient-level margins. Historical fiscal reports
are revised, and the matched sample conditions on observed follow-up.
No target-based feature selection, model tuning, or claim of security returns.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
R=Path('results'); OUT=R/'investment_indicators';OUT.mkdir(exist_ok=True)
p=pd.read_csv(R/'matched_pairs.csv',dtype={'treated':str,'control':str})
# Accounting identity: reported patient-service income = net revenue minus net expense.
# Derive implied patient-service expense rather than assume the raw operating-expense item
# reconciles to patient-service income (accounting scope can differ).
for s in ['t','c']:
 for phase in ['', 'post_']:
    k=f'{s}_{phase}'
    p[k+'implied_expense']=p[k+'rev']-p[k+'op']
    p[k+'rev_per_dis']=p[k+'rev']/p[k+'discharges']
    p[k+'exp_per_dis']=p[k+'implied_expense']/p[k+'discharges']
    p[k+'contract_share']=p[k+'contract']/p[k+'implied_expense'].replace(0,np.nan)
    p[k+'dis_per_bed']=p[k+'discharges']/p[k+'beds']
# Exact decomposition of log growth. Keep every revenue observation; use strictly positive expense for log expense.
def growth(kind):
    return 100*(np.log(p['t_post_'+kind]/p['t_'+kind])-np.log(p['c_post_'+kind]/p['c_'+kind]))
with np.errstate(divide='ignore',invalid='ignore'):
 p['volume']=growth('discharges');p['revenue']=growth('rev')
 p['revenue_intensity']=growth('rev_per_dis');p['expense']=growth('implied_expense')
 p['expense_intensity']=growth('exp_per_dis')
 p['conversion_spread']=p.revenue_intensity-p.expense_intensity
p=p.replace([np.inf,-np.inf],np.nan)
np.testing.assert_allclose(p.volume,p.vol_DID,atol=1e-10)
np.testing.assert_allclose(p.revenue,p.revenue_DID,atol=1e-10)
np.testing.assert_allclose(p.revenue,p.volume+p.revenue_intensity,atol=1e-10)
ok=p.expense.notna()
np.testing.assert_allclose(p.loc[ok,'expense'],p.loc[ok,'volume']+p.loc[ok,'expense_intensity'],atol=1e-10)
metrics=['volume','revenue','revenue_intensity','expense','expense_intensity','conversion_spread','margin_DID','op_profit_DID_normalised']
rng=np.random.default_rng(20261230);summary=[]
for label,d in [('all',p),*list(p.groupby('cohort'))]:
    e=d.groupby('event_id')[metrics].mean()
    for metric in metrics:
        z=e[metric].dropna().values
        boot=rng.choice(z,(10000,len(z)),replace=True).mean(1)
        summary.append([label,metric,len(z),d[metric].count(),z.mean(),*np.quantile(boot,[.025,.975])])
    print(label,'events',len(e),'pairs',len(d),'positive volume / declining revenue intensity',((e.volume>0)&(e.revenue_intensity<0)).sum(),'positive volume / declining margin',((e.volume>0)&(e.margin_DID<0)).sum(),flush=True)
s=pd.DataFrame(summary,columns=['cohort','metric','events','pairs','mean','lo','hi'])
s.to_csv(OUT/'accounting_summary.csv',index=False);print(s.to_string(index=False),flush=True)
# Pre-event paired differentials only. Capacity, staffing intensity and realised
# accounting intensity at baseline. No future outcomes or outcome-tuned features.
for v in ['margin','trend_margin','trend_vol','occ','contract_share']:
    p[v+'_gap']=p['t_'+v]-p['c_'+v]
for v in ['rev_per_dis','dis_per_bed','beds']:
    with np.errstate(divide='ignore',invalid='ignore'):
        p[v+'_gap']=np.log(p['t_'+v]/p['c_'+v])
p=p.replace([np.inf,-np.inf],np.nan)
f0=['margin_gap','trend_margin_gap','trend_vol_gap']
f1=f0+['occ_gap','contract_share_gap','rev_per_dis_gap','dis_per_bed_gap','beds_gap']
train=p[p.cohort=='development'].copy();test=p[p.cohort=='holdout'].copy()
ids=set(train.treated)|set(train.control)
test['facility_disjoint']=~(test.treated.isin(ids)|test.control.isin(ids))
print('split',len(train),train.event_id.nunique(),len(test),test.event_id.nunique(),'disjoint',test.facility_disjoint.sum(),test[test.facility_disjoint].event_id.nunique())
def ew(df):
    n=df.groupby('event_id').event_id.transform('size').to_numpy();return 1/n
rows=[];preds=[];coeff=[]
for target in ['margin_DID','revenue_intensity']:
    tr=train.dropna(subset=[target]);te=test.dropna(subset=[target]).copy()
    w=ew(tr);y=tr[target].to_numpy();te['development_mean']=np.average(y,weights=w);te['zero']=0.
    for name,feats in [('baseline_ridge',f0),('operations_ridge',f1)]:
        # alpha fixed, deliberately conservative at this sample size.
        model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=10))
        model.fit(tr[feats],y,ridge__sample_weight=w)
        te[name]=model.predict(te[feats]);coeff.extend([[target,name,k,float(v)] for k,v in zip(feats,model.named_steps['ridge'].coef_)])
    for subset,g in [('holdout',te),('facility_disjoint',te[te.facility_disjoint])]:
        # score event-level predictions; no pseudoreplication of pairs
        e=g.groupby('event_id')[[target,'development_mean','zero','baseline_ridge','operations_ridge']].mean()
        if len(e)==0:continue
        yy=e[target].values
        for name in ['development_mean','zero','baseline_ridge','operations_ridge']:
            yp=e[name].values;auc=roc_auc_score(yy<0,-yp) if len(set(yy<0))==2 else np.nan
            rows.append([target,subset,name,len(e),len(g),mean_absolute_error(yy,yp),np.sqrt(np.mean((yy-yp)**2)),auc])
        # paired bootstrap of event loss difference, operation vs baseline
        loss=np.abs(yy-e.operations_ridge.values)-np.abs(yy-e.baseline_ridge.values)
        b=rng.choice(loss,(10000,len(loss)),replace=True).mean(1)
        print(target,subset,'operations minus baseline MAE',loss.mean(),np.quantile(b,[.025,.975]),flush=True)
    for row in te.itertuples():
        preds.append([target,row.event_id,row.year,row.facility_disjoint,getattr(row,target),row.development_mean,row.zero,row.baseline_ridge,row.operations_ridge])
pd.DataFrame(rows,columns=['target','subset','model','events','pairs','mae','rmse','auc_negative']).to_csv(OUT/'forecast_summary.csv',index=False)
pd.DataFrame(preds,columns=['target','event_id','year','facility_disjoint','actual','development_mean','zero','baseline_ridge','operations_ridge']).to_csv(OUT/'forecast_predictions.csv',index=False)
pd.DataFrame(coeff,columns=['target','model','feature','coefficient']).to_csv(OUT/'ridge_coefficients.csv',index=False)
print(pd.DataFrame(rows,columns=['target','subset','model','events','pairs','mae','rmse','auc_negative']).to_string(index=False))

# Pre-trend sensitivity: extend the one-year pre-closure change in intensity
# over three years. Descriptive falsification check rather than a causal model.
panel=pd.read_csv(R/'panel_clean.csv',dtype={'ccn':str}).set_index(['ccn','year'])
pre=[]
for x in p.itertuples():
    a=x.treated.zfill(6);b=x.control.zfill(6)
    z=[]
    for c in [a,b]:
        now=panel.loc[(c,x.year-1)];lag=panel.loc[(c,x.year-2)]
        z.append(100*np.log((now.rev/now.discharges)/(lag.rev/lag.discharges)))
    pre.append(z[0]-z[1])
p['pre_intensity']=pre;p['adjusted_intensity']=p.revenue_intensity-3*p.pre_intensity
checks=[]
for label,d in [('all',p),*list(p.groupby('cohort'))]:
    e=d.groupby('event_id')[['revenue_intensity','pre_intensity','adjusted_intensity']].mean()
    for name in e:
        v=e[name].dropna().values;b=rng.choice(v,(10000,len(v)),replace=True).mean(1)
        checks.append([label,name,len(v),v.mean(),*np.quantile(b,[.025,.975])])
q=pd.DataFrame(checks,columns=['cohort','metric','events','mean','lo','hi'])
q.to_csv(OUT/'pretrend_sensitivity.csv',index=False);print(q.to_string(index=False))
