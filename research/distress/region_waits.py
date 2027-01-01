"""Out-of-time test of whether peers improve forecasts of reported long waits."""
import numpy as np
import pandas as pd
from pathlib import Path
import argparse
O=Path('results/shared')

def save(name,df,verify):
    f=O/(name+'.csv')
    if verify:
        pd.testing.assert_frame_equal(pd.read_csv(f),df.reset_index(drop=True),check_dtype=False,atol=1e-8,rtol=1e-8)
    else: df.to_csv(f,index=False,float_format='%.12g')

def ridge(x,y,train,test):
    mu=x[train].mean(0);sd=x[train].std(0)
    z=(x-mu)/np.maximum(sd,1e-8)
    a=z[train]
    b=np.linalg.solve(a.T@a+10*np.eye(a.shape[1]),a.T@(y[train]-y[train].mean()))
    return np.clip(y[train].mean()+z[test]@b,0,100)

def forecast(d):
    d=d.sort_values(['provider','month']).copy()
    d['t']=pd.PeriodIndex(d.month,freq='M').asi8
    d['share']=100*d.late/d.queue.replace(0,np.nan)
    g=d.groupby('provider')
    d['target']=g.share.shift(-1).where(g.t.shift(-1)==d.t+1)
    d['target_month']=g.month.shift(-1)
    for k in ['activity','queue','share']:
        d['past_'+k]=g[k].shift(1).where(g.t.shift(1)==d.t-1)
    d=d[(d.activity>=100)&(d.queue>=100)&d.parent.notna()].copy()
    # Construct peer summaries on the origin cross-section, never on future responders.
    for label,groups in [('national',['month']),('peer',['month','parent'])]:
        a=d.groupby(groups)
        excl=lambda k:a[k].transform('sum')-d[k]
        d[label+'_late']=100*excl('late')/excl('queue').replace(0,np.nan)
        d[label+'_load']=excl('queue')/excl('activity').replace(0,np.nan)
    # Secondary comparison: add actual throughput level and growth to the peer features.
    # Use the same provider set for both sides of each growth ratio.
    valid=d.past_activity>0
    gcols=['month','parent']
    def neighbour(field):
        z=d[field].where(valid,0)
        return z.groupby([d.month,d.parent]).transform('sum')-z
    d['peer_level']=np.log1p(neighbour('activity'))
    d['peer_change']=d.peer_level-np.log1p(neighbour('past_activity'))
    d=d.dropna().query("past_activity>0 and past_queue>0").copy()
    phi=d.t*2*np.pi/12
    own=np.column_stack([d.share,d.share-d.past_share,np.log(d.queue),np.log(d.activity),
        np.log(d.queue/d.past_queue),np.log(d.activity/d.past_activity),np.sin(phi),np.cos(phi)])
    nat=np.c_[own,d.national_late,d.national_load]
    peer=np.c_[nat,d.peer_late,d.peer_load]
    peers=np.c_[own,d.peer_late,d.peer_load,d.peer_level,d.peer_change]
    tr=(d.target_month<'2025-05').to_numpy()
    assert d.target_month[tr].max()=='2025-04' and d.target_month[~tr].min()=='2025-05'
    out=d.loc[~tr,['test','target_month','parent','provider','target','share','peer_late','peer_load']].copy()
    out['persistence']=out.share
    for name,x in [('own',own),('national',nat),('peer',peer),('own_peers',peers)]:
        out[name]=ridge(x,d.target.to_numpy(),tr,~tr)
    out['train_n']=tr.sum()
    return out

def main(verify):
    data=pd.read_csv(O/'regional.csv')
    pred=pd.concat([forecast(g) for _,g in data.groupby('test')],ignore_index=True)
    rows=[];monthly=[]
    for test,d in pred.groupby('test'):
        months=sorted(d.target_month.unique())
        assert len(months)==18
        rng=np.random.default_rng(501)
        ids=(rng.integers(0,18,(5000,6,1))+np.arange(3))%18
        for rule in ['persistence','own','national','peer','own_peers']:
            baseline='own' if rule=='own_peers' else 'national'
            e=d[rule]-d.target
            t=d.assign(err=e.abs(),diff=e.abs()-(d[baseline]-d.target).abs()).groupby('target_month')
            z=t['diff'].agg(['sum','size']).to_numpy()
            samples=z[ids].sum((1,2))
            rows.append([test,rule,d.train_n.iloc[0],len(d),d.provider.nunique(),e.abs().mean(),
                         np.sqrt(np.mean(e**2)),z[:,0].sum()/len(d),*np.quantile(samples[:,0]/samples[:,1],[.025,.975]),int((z[:,0]<0).sum())])
            monthly.extend([[test,rule,k,len(g),g.err.mean(),g['diff'].mean()] for k,g in t])
    summary=pd.DataFrame(rows,columns='test method training n providers mae rmse delta lo hi better_months'.split())
    save('forecast_rows',pred,verify)
    save('forecast_summary',summary,verify)
    save('months',pd.DataFrame(monthly,columns='test method target_month n mae delta'.split()),verify)
    print(summary.round(5).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
