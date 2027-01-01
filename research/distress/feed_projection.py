"""Outcomes that never enter a PPO reward: held-area activity and waiting burden.
Use equal-capacity linear predictors. Measure forecast error, not effects."""
import numpy as np,pandas as pd
from feed_eval import write
from feed_panel import O,build
import argparse
def measurements(m,fit):
    z=build(m,fit)[0]; df=pd.read_csv(O/'modalities.csv')
    l=df[df.test==m].pivot(index='provider',columns='month',values='late')
    out=[]
    for origin,g in z.groupby('origin'):
        k=pd.period_range(pd.Period(origin)-12,periods=18,freq='M').astype(str)
        a=g[list(range(18))].to_numpy()
        q=g[['q'+str(i) for i in range(18)]].to_numpy()
        b=a[:,:9].mean(1,keepdims=True)
        late=l.loc[g.provider,k].values
        assert np.isfinite(late).all()
        t=g[['provider','origin','parent','fold']].copy()
        for key,v in [('activity',a),('waiting',late),('queue',q)]:
            # Average stock over a six-month window, not unique patients.
            t[key]=v[:,12:].mean(1)
            for label,end in [('fresh',12),('old',10)]:
                for i in range(3):t[key+label+str(i)]=v[:,end-3+i]/b[:,0]
        t['units']=b[:,0]
        out.append(t)
    return pd.concat(out,ignore_index=True)
def fitpred(tr,te,fields,y):
    x=np.column_stack([np.ones(len(tr)),tr[fields]])
    z=np.column_stack([np.ones(len(te)),te[fields]])
    b=np.linalg.lstsq(x,tr[y]/tr.units,rcond=None)[0]
    return np.maximum(0,z@b)*te.units
def run(verify):
    rows=[];detail=[]
    for m in ['MRI','CT']:
        a=measurements(m,True);b=measurements(m,False)
        for y in ['activity','waiting']:
            scenarios={'recent':['activity'],'old':['activity'],'backlog':['queue'],'six_weeks':['waiting'],'both':['activity','queue','waiting']}
            preds=[]
            for fold in range(8):
                tr=a[a.fold!=fold];te=b[b.fold==fold]
                assert not set(tr.provider)&set(te.provider)
                r=te[['provider','origin','parent',y]].copy().rename(columns={y:'actual'})
                for key,fields in scenarios.items():
                    ix=[v+('old' if key=='old' else 'fresh')+str(i) for v in fields for i in range(3)]
                    r[key]=fitpred(tr,te,ix,y)
                r['persistence']=te[[y+'fresh'+str(i) for i in range(3)]].mean(axis=1)*te.units
                preds.append(r)
            z=pd.concat(preds,ignore_index=True)
            detail.append(z.assign(service=m,outcome=y))
            rng=np.random.default_rng(518)
            for col in [*scenarios,'persistence']:
                cmp='recent' if y=='activity' else 'six_weeks'
                g=pd.DataFrame(dict(x=(z[col]-z.actual).abs(),ref=(z[cmp]-z.actual).abs(),actual=z.actual)).groupby(z.parent).sum()
                w=rng.multinomial(len(g),np.ones(len(g))/len(g),5000)
                lo,hi=np.quantile(100*(w@(g.x-g.ref))/(w@g.actual),[.025,.975])
                rows.append([m,y,col,len(z),len(g),100*g.x.sum()/g.actual.sum(),100*(g.x-g.ref).sum()/g.actual.sum(),lo,hi])
    res=pd.DataFrame(rows,columns='service outcome predictor n regions wape delta low high'.split())
    write(res,'projections',verify)
    write(pd.concat(detail,ignore_index=True),'projection_inputs',verify)
    print(res.round(2).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    run(p.parse_args().verify)