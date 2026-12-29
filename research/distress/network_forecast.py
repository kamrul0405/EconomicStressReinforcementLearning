"""Pre-specified exploratory predictive baseline, no use of future closure labels.
Network features use only neighboring hospitals' same historical fiscal report.
Predictions target two fiscal years later; revised reports are not true filing vintages.
Fixed holdout years 2021/22 -> 2023/24; train <=2018, validate 2019/20.
"""
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.neighbors import BallTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,roc_auc_score
O=Path('results')
p=pd.read_csv(O/'panel_clean.csv',dtype={'ccn':str,'zip':str})
p=p[p.lat.notna()].copy()
p['log_rev']=np.log(p.rev);p['log_beds']=np.log(p.beds);p['log_dis']=np.log(p.discharges)
p['fte_per_bed']=p.fte/p.beds;p['contract_share']=p.contract/p.opex.replace(0,np.nan)
p['current_ratio']=(p.current_assets/p.current_liab.replace(0,np.nan)).clip(0,10)
p['asset_ratio']=(p.assets/p.rev).clip(0,5);p['cah']=(p.type=='CAH').astype(int)
p['low_liquidity']=(p.current_ratio<1).where(p.current_ratio.notna())
p['negative_margin']=(p.margin<0).astype(float)
p['deep_distress']=(p.margin<-.05).astype(float)
p['vol_per_bed']=p.discharges/p.beds
network=['count25','nearest','weighted_margin','distressed_capacity_share','negative_capacity_share','weighted_liquidity_risk','neighbor_beds_relative','network_occupancy','own_market_bed_share']
for f in network:p[f]=np.nan
for y,g in p.groupby('year'):
    loc=np.radians(g[['lat','lon']].values)
    ids,ds=BallTree(loc,metric='haversine').query_radius(loc,r=25/3958.8,return_distance=True,sort_results=True)
    val=g[['margin','beds','deep_distress','negative_margin','low_liquidity','occ']].to_numpy(dtype=float)
    rows=[]
    for j,(idx,dd) in enumerate(zip(ids,ds)):
        keep=idx!=j; idx=idx[keep];dd=dd[keep]*3958.8
        if not len(idx):
            rows.append([0,25,np.nan,np.nan,np.nan,np.nan,0,np.nan,1]);continue
        w=val[idx,1]/(5+dd); v=val[idx]
        def avg(k):
            valid=np.isfinite(v[:,k]);return np.average(v[valid,k],weights=w[valid]) if valid.any() else np.nan
        rows.append([len(idx),dd.min(),avg(0),avg(2),avg(3),avg(4),v[:,1].sum()/val[j,1],avg(5),val[j,1]/(val[j,1]+v[:,1].sum())])
    p.loc[g.index,network]=rows
    print('year',y,'hospitals',len(g),flush=True)
prev=p[['ccn','year','margin','log_dis','log_rev']].copy();prev['year']+=1
prev=prev.rename(columns={'margin':'lag_margin','log_dis':'lag_dis','log_rev':'lag_rev'})
p=p.merge(prev,on=['ccn','year'],how='left')
p['margin_trend']=p.margin-p.lag_margin;p['dis_trend']=p.log_dis-p.lag_dis;p['rev_trend']=p.log_rev-p.lag_rev
p['occ_x_distress']=p.occ*p.distressed_capacity_share
fut=p[['ccn','year','margin','discharges']].copy();fut.year-=2;fut=fut.rename(columns={'margin':'target_margin','discharges':'target_discharges'})
p=p.merge(fut,on=['ccn','year'],how='left');p['target_change']=(p.target_margin-p.margin)*100
# All eligible baseline rows with known two-year future margin; survivor condition explicitly reported.
p=p[p.year.between(2013,2022)].replace([np.inf,-np.inf],np.nan)
print('future attrition',p.groupby('year').target_change.agg(['size','count']),flush=True)
p=p[p.target_change.notna()]
own=['margin','log_rev','log_beds','log_dis','occ','fte_per_bed','contract_share','current_ratio','asset_ratio','cah','vol_per_bed','margin_trend','dis_trend','rev_trend']
ext=own+network+['occ_x_distress']
train=p[p.year<=2018];val=p[p.year.between(2019,2020)];test=p[p.year>=2021].copy()
# Fixed model family and hyperparameters; no selection on validation or test.
preds={}
for name,features in [('own',own),('network',ext)]:
    for algo in ['ridge','hgb']:
        if algo=='ridge':model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),Ridge(alpha=30))
        else:model=HistGradientBoostingRegressor(max_iter=120,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=10,random_state=32)
        model.fit(train[features],train.target_change)
        pred=model.predict(test[features]);test[f'{algo}_{name}']=pred
        print(algo,name,'train',len(train),'test',len(test),'val MAE',mean_absolute_error(val.target_change,model.predict(val[features])),'test MAE',mean_absolute_error(test.target_change,pred),flush=True)
test['zero_change']=0.
test['prior_trend']=test.margin_trend.fillna(0)*200
rows=[]
for y,g in [('all',test),*list(test.groupby('year'))]:
    for n in ['zero_change','prior_trend','ridge_own','ridge_network','hgb_own','hgb_network']:
        t=g.target_change.values;pred=g[n].values;negative=t<-3
        rows.append([y,n,len(g),mean_absolute_error(t,pred),root_mean_squared_error(t,pred),roc_auc_score(negative,-pred)])
rr=pd.DataFrame(rows,columns=['test_year','model','n','mae_pp','rmse_pp','auc_deterioration_gt3pp'])
print(rr.to_string(index=False),flush=True);rr.to_csv(O/'forecast_comparison.csv',index=False)
# Paired loss difference; cluster bootstrap CCN, not rows. Descriptive because spatial dependence remains.
rng=np.random.default_rng(21)
for algo in ['ridge','hgb']:
    test['diff']=abs(test.target_change-test[f'{algo}_network'])-abs(test.target_change-test[f'{algo}_own'])
    gp=test.groupby('ccn')['diff'].agg(['sum','count']); ix=rng.integers(0,len(gp),size=(1000,len(gp)))
    boot=gp['sum'].values[ix].sum(1)/gp['count'].values[ix].sum(1)
    print('network minus own MAE',algo,test['diff'].mean(),np.quantile(boot,[.025,.975]),flush=True)
test.to_csv(O/'forecast_holdout.csv',index=False)
