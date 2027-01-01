"""Supplementary analyst QA only: independently perturb folds, time and seeds.
No tuning on scores and no refitting. Computational sensitivity, not a P value."""
from pathlib import Path
from itertools import combinations,product
import zipfile,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np
import argparse
D=Path('results/scarcity/feed')
data=pd.read_csv(D/'ledgers.csv')
res=[]
for name in ['MRI','CT']:
    f=data.query('service==@name and cap==1 and lead==1')
    q=f.groupby(['policy','fold','period','seed']).paid.sum()
    pay={}
    for pol in ['stale','fresh','rule_fresh','rule_stale']:
        t=q.loc[pol].unstack()
        assert not t.isna().any().any() and len(t)==24
        pay[pol]=np.broadcast_to(t.values.reshape(8,3,-1),(8,3,6))
    m=np.stack([pay[k] for k in ['stale','fresh','rule_fresh','rule_stale']])
    def score(e):
        older,new,rule,oldrule=e
        return 100*np.array([1-new/older,1-new/rule,(older-rule)/oldrule,1-new/oldrule])
    print(name,score(m.sum((1,2,3))))
    for drop in [1,2,3,4]:
        a=[]
        for folds,time,k in product(combinations(range(8),drop),range(3),range(6)):
            x=np.delete(np.delete(np.delete(m,folds,axis=1),time,axis=2),k,axis=3)
            v=score(x.sum((1,2,3)))
            res.append([name,drop,':'.join(map(str,folds)),time,k,*v])
            a.append(v)
        a=np.array(a)
        print(drop,len(a),a.min(0).round(3),a.max(0).round(3),(a>0).sum(0))
summary=pd.DataFrame(res,columns='service nfolds excluded period_index seed_index timely_vs_stale timely_vs_rule data_minus_model both'.split())
p=argparse.ArgumentParser()
p.add_argument('--verify',action='store_true')
path=D/'deletion_check.csv'
if p.parse_args().verify:
    pd.testing.assert_frame_equal(summary,pd.read_csv(path,dtype={'excluded':str}),atol=1e-8,rtol=1e-8)
else:summary.to_csv(path,index=False,float_format='%.12g')
