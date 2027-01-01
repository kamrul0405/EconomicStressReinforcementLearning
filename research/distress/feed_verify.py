"""Offline check of the primary comparison. Rebuild observations from raw panel
rows, then follow the actual policy path and pay monthly. No feed modules."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd
D=Path('results/scarcity/feed')
def test():
    a=pd.read_csv(D.parent/'modalities.csv')
    ledger=pd.read_csv(D/'ledgers.csv').query('lead==1 and cap==1')
    rules=pd.read_csv(D/'thresholds.csv').query('lead==1 and cap==1')
    weights={}
    seeds=[21,42,63,84,105,126]
    count=0
    for service in ['MRI','CT']:
        data=a[a.test==service].copy()
        original=data[data.month=='2023-06'].set_index('provider').parent
        matrix=data.pivot(index='provider',columns='month',values='activity')
        matrix=matrix.reindex(original.index)
        totals=set()
        for period in ['2025-05','2025-11','2026-05']:
            timeline=pd.period_range(end=pd.Period(period)+5,periods=18).astype(str)
            for index,region in enumerate(sorted(set(original.dropna()))):
                fold=index%8
                panel=matrix.loc[original==region,timeline].dropna().to_numpy()
                use=panel[(panel[:,:12].min(1)>0)&(panel[:,:9].mean(1)>=100)]
                if len(use)<2:continue
                totals.add(region)
                ref=ledger[(ledger.region==region)&(ledger.period==period)&(ledger.service==service)]
                assert ref['fold'].eq(fold).all() and len(ref)>0
                k=(service,fold)
                if k not in weights:weights[k]=dict(np.load(D/f'{service}_1_{fold}'/'ppo_3600.npz'))
                w=weights[k]
                b=use[:,:9].mean(1);inc=b*.1;share=inc/inc.sum()
                for arm,lag in [('fresh',0),('stale',2)]:
                    cfg=rules[(rules.fold==fold)&(rules.service==service)&(rules.observation==arm)].iloc[0]
                    fee=np.zeros(7);owned=np.zeros((7,len(b)),bool)
                    for month in range(6):
                        end=month+12-lag
                        h=np.clip((use[:,end-3:end]-b[:,None])/inc[:,None],0,1)
                        avg=h.mean(1)
                        obs=np.column_stack([np.full(len(b),month/5),avg,h[:,2],np.full(len(b),avg@share),share,np.full(len(b),.5)])
                        decision=np.zeros_like(owned,dtype=int)
                        for i in range(6):
                            n=i+(6 if lag else 0)
                            hidden=np.tanh((2*obs-1)@w['W'][n]+w['b'][n])
                            decision[i]=(hidden@w['A'][n]+w['c'][n]).argmax(1)
                        decision[6]=np.where((avg>=cfg.buy)&(month<cfg.months),2,np.where(avg>=cfg.rent,1,0))
                        rental=(~owned)&(decision==1);purchase=(~owned)&(decision==2)
                        demand=np.maximum(use[:,month+12]-b,0)
                        spot=np.maximum(0,demand-(owned|rental)*inc).sum(1)
                        fee+=(.6*rental+2.4*purchase)@inc+spot+np.maximum(0,spot-inc.sum())
                        owned|=purchase
                    bill=list(ref[ref.policy==arm].sort_values('seed').paid)+[ref[ref.policy=='rule_'+arm].paid.item()]
                    np.testing.assert_allclose(fee,bill,atol=1e-6,rtol=1e-8)
                    count+=len(fee)
        assert len(totals)==34
    print(count,'independent policy-region-window bills checked')
if __name__=='__main__':test()