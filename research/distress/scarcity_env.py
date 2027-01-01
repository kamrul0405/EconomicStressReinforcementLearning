"""Replicated six-month imaging decisions. All features use pre-action histories."""
from pathlib import Path
import pandas as pd
import numpy as np
O=Path('results/scarcity')
SEEDS=[21,42,63,84,105,126]
ARMS=['ordinary','masked','informed']
CAP=[.5,1.,1.5]
CHECK=[100,450,900,1800]
TEST=['2025-05','2025-11','2026-05']
def cohort(name='MRI',fit=False):
    d=pd.read_csv(O/('contracts_extra.csv' if name in ['DEXA_SCAN','FLEXI_SIGMOIDOSCOPY'] else 'scopes.csv' if name in ('COLONOSCOPY','GASTROSCOPY') else 'modalities.csv'))
    d=d[d.test==name]
    assert name=='MRI' or not fit
    aw=d.pivot(index='provider',columns='month',values='activity')
    pw=d.pivot(index='provider',columns='month',values='parent')
    dates=pd.period_range('2023-07','2024-11',freq='M').astype(str) if fit else TEST
    blocks=[]
    for origin in dates:
        k=pd.period_range(pd.Period(origin)-12,periods=18,freq='M').astype(str)
        a=aw[k];parent=pw[k[12:]]
        ok=((a>0).all(axis=1)&(a.iloc[:,:9].mean(axis=1)>=100)&
            parent.notna().all(axis=1)&(parent.nunique(axis=1)==1))
        z=a[ok].copy()
        z.columns=list(range(18))
        z['parent']=parent.loc[ok].iloc[:,0];z['origin']=origin
        blocks.append(z[z.groupby('parent').parent.transform('size')>=2].reset_index())
    z=pd.concat(blocks,ignore_index=True)
    ids=pd.factorize(z.origin+'_'+z.parent)[0]
    b=z[list(range(9))].mean(axis=1).to_numpy()*.1
    load=np.maximum(z[list(range(9,18))].to_numpy()/b[:,None]-10,0)
    prior=load.clip(max=1)
    use=np.stack([prior[:,t:t+3].mean(1) for t in range(6)],1)
    last=prior[:,2:8]
    total=np.bincount(ids,weights=b)
    share=b/total[ids]
    regional=np.zeros((len(total),6))
    np.add.at(regional,ids,use*share[:,None])
    horizon=np.broadcast_to(np.arange(6)/5,use.shape)
    # Broadcast month, trailing use, last use, weighted regional use and size.
    x=np.stack([horizon,use,last,regional[ids],np.broadcast_to(share[:,None],use.shape)],2)*2-1
    return dict(meta=z[['provider','origin','parent']],id=ids,w=b,tot=total,d=load[:,3:],x=x,use=use)

def actions(raw):
    # 0 spot, 1 rent, 2 buy, 3 already owned
    bought=raw==2
    return np.where(bought.cumsum(1)>bought.astype(int),3,raw)

def cost(env,raw,cap):
    a=actions(raw)
    assert np.all((a==2).sum(1)<=1)
    w=env['w'][:,None]
    fee=w*((a==1)*.6+(a==2)*2.4)
    requested=w*np.maximum(0,env['d']-(a!=0))
    total=np.zeros((len(env['tot']),6))
    np.add.at(total,env['id'],requested)
    gap=np.maximum(0,total-cap*env['tot'][:,None])
    paid=np.bincount(env['id'],weights=(fee+requested).sum(1))+gap.sum(1)
    return paid,gap.sum(1),np.bincount(env['id'],weights=w[:,0]*(a==2).any(1))

def policy(env,cap,weights):
    x=env['x']
    xs=np.concatenate([x,np.full((*x.shape[:2],1),2*(cap-1))],axis=-1)
    return (np.tanh(xs@weights['W']+weights['b'])@weights['A']+weights['c']).argmax(-1)