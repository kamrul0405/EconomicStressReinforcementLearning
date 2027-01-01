"""Physical offset bounds: actual net pressure vs breaking calendar alignment.
No billing assumptions, transport optimisation or attribution of unobserved demand."""
import numpy as np,pandas as pd,argparse
from feed_eval import write
from feed_panel import build
def run(verify):
    rng=np.random.default_rng(42305)
    records=[];totals=[]
    for name in ['MRI','CT']:
        frame=build(name,False)[0]
        for basis in ['same_month','trailing','recent','growth']:
            # Schedule six months together; no look ahead. Growth comparison uses
            # the three pre-period months vs the three months before those.
            for buffer in [0,.05,.10,.15]:
                for period,z in frame.groupby('origin'):
                    regions=z.groupby('parent')[list(range(18))].sum()
                    a=regions.to_numpy()
                    prior=a[:,:6]
                    if basis=='same_month': baseline=prior
                    elif basis=='trailing': baseline=a[:,:12].mean(1,keepdims=True)
                    elif basis=='recent':baseline=a[:,9:12].mean(1,keepdims=True)
                    else:baseline=prior*(a[:,9:12].mean(1)/a[:,6:9].mean(1))[:,None]
                    margin=a[:,12:]-baseline*(1+buffer)
                    local=np.maximum(margin,0).sum(0)
                    national=np.maximum(margin.sum(0),0)
                    spare=np.maximum(-margin,0).sum(0)
                    assert np.allclose(local-national,np.minimum(local,spare))
                    partial=np.minimum(local,spare*.25)
                    # Conditional counterfactual: independently rotate each regional
                    # sequence within its evaluation block. Preserve levels and order
                    # around the circle; remove synchronisation, including seasonality.
                    shift=rng.integers(0,6,size=(2000,len(a),1))
                    aligned=margin[np.arange(len(a))[None,:,None],(shift+np.arange(6))%6]
                    counter=local.sum()-np.maximum(aligned.sum(1),0).sum(1)
                    for t in range(6):
                        records.append([name,basis,buffer,period,str(pd.Period(period)+t),len(a),a[:,12+t].sum(),local[t],spare[t],national[t],partial[t]])
                    totals.append([name,basis,buffer,period,local.sum(),national.sum(),partial.sum(),counter.mean(),*np.quantile(counter,[.025,.975])])
    m=pd.DataFrame(records,columns='service basis buffer block month regions actual excess spare remaining movable25'.split())
    d=pd.DataFrame(totals,columns='service basis buffer block excess remaining movable25 rotated low high'.split())
    g=d.groupby(['service','basis','buffer'],as_index=False)[['excess','remaining','movable25','rotated']].sum()
    g['offset']=1-g.remaining/g.excess
    g['independent_offset']=g.rotated/g.excess
    g['limited_offset']=g.movable25/g.excess
    write(m,'pool_months',verify);write(d,'pool_blocks',verify);write(g,'pool_summary',verify)
    print(g.query('buffer==0 or basis=="same_month"').round(3).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    run(p.parse_args().verify)