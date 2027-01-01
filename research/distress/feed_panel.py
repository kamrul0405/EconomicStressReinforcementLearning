"""Fixed pre-action catchments; simulated capacity above recorded baseline."""
import numpy as np
import pandas as pd
from scarcity_env import O,SEEDS,CAP,TEST
from functools import lru_cache
D=O/'feed'
ARMS=['fresh','stale','queue']
@lru_cache(None)
def build(name,fit):
    df=pd.read_csv(O/'modalities.csv')
    df=df[df.test==name]
    org=df[df.month=='2023-06'].set_index('provider').parent.dropna()
    folds={a:i%8 for i,a in enumerate(sorted(org.unique()))}
    dates=pd.period_range('2023-07','2024-11',freq='M').astype(str) if fit else TEST
    aw=df.pivot(index='provider',columns='month',values='activity')
    qw=df.pivot(index='provider',columns='month',values='queue')
    out=[];audit=[]
    for origin in dates:
        months=pd.period_range(pd.Period(origin)-12,periods=18,freq='M').astype(str)
        a=aw[months];q=qw[months]
        pre=(a.iloc[:,:12]>0).all(axis=1)&(a.iloc[:,:9].mean(axis=1)>=100)
        fixed=pre&a.index.isin(org.index)
        ok=fixed&a.notna().all(axis=1)&q.iloc[:,:17].notna().all(axis=1)
        z=a[ok].copy();z.columns=range(18)
        z['parent']=org;z['origin']=origin;z['fold']=z.parent.map(folds)
        z[['q'+str(i) for i in range(18)]]=q[ok].values
        keep=z.groupby('parent').parent.transform('size')>=2
        out.append(z[keep].reset_index())
        audit.append([name,fit,origin,len(a),pre.sum(),fixed.sum(),ok.sum(),keep.sum(),(a[ok].iloc[:,12:]==0).sum().sum()])
    return pd.concat(out,ignore_index=True),audit
def panel(name,fold,fit,latency=False):
    z=build(name,fit)[0]
    z=z[(z.fold!=fold) if fit else (z.fold==fold)].reset_index(drop=True)
    if fit and latency:
        z=z[z.origin<='2024-09'].reset_index(drop=True)
    ids=pd.factorize(z.origin+'_'+z.parent)[0]
    b=z[list(range(9))].mean(axis=1).to_numpy()*.1
    activity=z[list(range(18))].to_numpy()
    load=np.maximum(activity/b[:,None]-10,0)
    q=z[['q'+str(i) for i in range(18)]].to_numpy()
    # Scale changes in queues by the same increment (10% of baseline activity).
    backlog=np.maximum((q-q[:,:9].mean(1)[:,None])/b[:,None],0)
    total=np.bincount(ids,weights=b);share=b/total[ids]
    obs=[];features=[]
    for src,start in ([(load,9),(load,8),(load,7)] if latency else [(load,9),(load,7),(backlog,9)]):
        window=src[:,start:start+8].clip(max=1)
        use=np.stack([window[:,t:t+3].mean(1) for t in range(6)],1)
        last=window[:,2:8]
        regional=np.zeros((len(total),6))
        np.add.at(regional,ids,use*share[:,None])
        time=np.broadcast_to(np.arange(6)/5,use.shape)
        obs.append(use)
        features.append(np.stack([time,use,last,regional[ids],np.broadcast_to(share[:,None],use.shape)],2)*2-1)
    return dict(meta=z[['provider','origin','parent','fold']],id=ids,w=b,tot=total,d=load[:,12:],x=np.stack(features),use=np.stack(obs))
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    audit=[]
    for m in ['MRI','CT']:
        for fit in [True,False]:audit+=build(m,fit)[1]
        for i in range(8):
            a=panel(m,i,True);b=panel(m,i,False)
            for col in ['provider','parent']:assert not set(a['meta'][col])&set(b['meta'][col])
            print(m,i,len(a['w']),len(b['w']),b['meta'].parent.nunique())
    f=pd.DataFrame(audit,columns='modality fit start providers pre mapped complete included zero_months'.split())
    f.to_csv(D/'audit.csv',index=False);print(f[~f.fit])