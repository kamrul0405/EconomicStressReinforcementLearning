"""Historical growth conversion: fixed calendar split, conditional on observed future growth."""
from pathlib import Path
import argparse,hashlib,io
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
O=Path('results/conversion');O.mkdir(exist_ok=True,parents=True)
def run(path,verify=False):
    p=pd.read_csv(path,dtype={'ccn':str}).sort_values(['ccn','year'])
    assert p.occ.notna().all()
    assert not p.duplicated(['ccn','year']).any()
    # Identical provider and exactly one fiscal year ahead.
    f=p[['ccn','year','type','state','margin','discharges']].rename(columns={k:k+'_next' for k in ['type','state','margin','discharges']})
    f.year-=1
    a=p.merge(f,on=['ccn','year'],validate='one_to_one')
    a=a[(a.type==a.type_next)&(a.state==a.state_next)].copy()
    a['end_year']=a.year+1
    a['growth']=a.discharges_next/a.discharges-1
    a['growing']=100*a.discharges_next>105*a.discharges
    a['change_pp']=100*(a.margin_next-a.margin)
    a['loss']=(a.change_pp< -1).astype(int)
    a['still_negative']=(a.margin_next<0).astype(int)
    a['sign']=np.where(a.margin<0,'negative','nonnegative')
    a['loss2']=(a.change_pp< -2).astype(int)
    a['any_loss']=(a.change_pp<0).astype(int)
    a['log_beds']=np.log(a.beds)
    a['cah']=(a.type=='CAH').astype(int)
    a['current_ratio']=(a.current_assets/a.current_liab.where(a.current_liab>0)).clip(0,10)
    a['liq']=np.select([a.current_ratio.isna(),a.current_ratio<1],['missing','<1'],default='>=1')
    a['occupancy']=np.select([a.occ<.50,a.occ<.75],['<50%','50-75%'],default='>=75%')
    a['margin_group']=pd.cut(a.margin,[-np.inf,-.10,-.05,0,.10,np.inf],right=False,labels=['<-10%','-10 to -5%','-5 to 0%','0 to 10%','>=10%'])
    # Restrict to observed >5% growth. This is a scenario conditional on realized growth, NOT a prospective forecast of growth.
    train=a[(a.end_year<=2021)&(a.growing)].copy()
    test=a[(a.end_year>=2022)&(a.end_year<=2024)&(a.growing)].copy()
    assert train.end_year.max()<test.end_year.min()
    test['pred_base']=test.type.map(train.groupby('type').loss.mean())
    before=test[['margin','occ','current_ratio','log_beds','cah']].copy()
    for name,cols in [('margin',['cah','margin']),('headroom',['cah','margin','occ','current_ratio','log_beds'])]:
        model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(C=1,max_iter=1000))
        model.fit(train[cols],train.loss)
        test['pred_'+name]=model.predict_proba(test[cols])[:,1]
    pd.testing.assert_frame_equal(before,test[before.columns])
    states=sorted(test.state.unique())
    # Resample states, retaining complete providers and time runs together.
    rng=np.random.default_rng(912)
    W=rng.multinomial(len(states),np.ones(len(states))/len(states),size=3000)
    def bands(g,values):
        xy=g.assign(value=np.asarray(values)).groupby('state').value.agg(['sum','size']).reindex(states,fill_value=0)
        n=W@xy['size'].to_numpy()
        v=np.divide(W@xy['sum'].to_numpy(),n,where=n>0,out=np.full(n.shape,np.nan,dtype=float))
        return np.nanpercentile(v,[2.5,97.5])
    def stat(g):
        return [len(g),g.ccn.nunique(),g.state.nunique(),g.loss.mean(),*bands(g,g.loss),g.any_loss.mean(),g.loss2.mean(),g.change_pp.median(),g.still_negative.mean(),(g.change_pp>0).mean()]
    rows=[]
    for name,col in [('all',None),('facility','type'),('occupancy','occupancy'),('liquidity','liq'),('starting_margin','margin_group'),('end_year','end_year')]:
        for typ,s in ([('all',test)] if col is None else test.groupby(col,sort=True,observed=True)):
            rows.append([name,typ,*stat(s)])
    for t,s in test.groupby('type'):
        for name,col in [('occupancy','occupancy'),('liquidity','liq'),('starting sign','sign')]:
            for typ,g in s.groupby(col):
                rows.append([t+' '+name,typ,*stat(g)])
    for typ,g in a[(a.end_year>=2022)&(a.end_year<=2024)&(a.growth<=0)].groupby('type'):
        rows.append(['non-growing comparison',typ,*stat(g)])
    summary=pd.DataFrame(rows,columns=['group','level','n','providers','states','loss_rate','lo','hi','any_fall','loss_gt2pp','median_change_pp','end_negative_margin','improved_margin'])
    metrics=[]
    for t,g in [('all',test),*test.groupby('type')]:
        for name in ['base','margin','headroom']:
            err=(g['pred_'+name]-g.loss)**2
            diff=err-(g['pred_margin']-g.loss)**2
            metrics.append([t,name,len(g),err.mean(),roc_auc_score(g.loss,g['pred_'+name]),diff.mean(),*bands(g,diff)])
    score=pd.DataFrame(metrics,columns=['type','model','n','brier','auc','brier_minus_margin','lo','hi'])
    denom=[]
    for (yr,typ),g in a.groupby(['end_year','type']):
        denom.append([yr,typ,len(g),g.ccn.nunique(),int((g.growth>0).sum()),int((g.growing).sum()),int(((g.growing)&(g.loss==1)).sum())])
    denom=pd.DataFrame(denom,columns=['end_year','type','stable_type_state_adjacent_pairs','providers','positive_growth','growth_gt5pct','growth_gt5_loss_gt1pp'])
    for name,s in [('summary',summary),('model_scores',score),('annual_denominators',denom)]:
        target=O/f'{name}.csv'
        if verify: pd.testing.assert_frame_equal(pd.read_csv(target),pd.read_csv(io.StringIO(s.to_csv(index=False))),atol=1e-10,rtol=1e-10)
        else:s.to_csv(target,index=False)
    print('Input SHA256',hashlib.sha256(Path(path).read_bytes()).hexdigest(),'All adjacent stable pairs:',len(a),'train/test growth cases:',len(train),len(test))
    print(summary.to_string(index=False));print(score.to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--panel',default='results/panel_clean.csv')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args();run(args.panel,args.verify)




