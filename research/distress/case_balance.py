"""Test whether mean interaction reflects a typical case; offline, no policy fitting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent/'results'
OUT = D/'case_balance'
KEY = ['deploy', 'extra', 'build']
EPS = 1e-9

def compute():
    v = pd.read_csv(D/'staff_value/ablation.csv', dtype={'seed':str})
    x = v.query("sample=='test' and seed!='DP'").copy()
    assert len(x)==10*36*4*3
    index = KEY+['seed','floor']
    assert x.groupby(index).arm.nunique().eq(4).all()
    # Compute from absolute discounted values, independently of the stored increments.
    a = x.pivot(index=index,columns='arm',values='npv')
    a['joint'] = a.both80-a.neither
    a['interaction'] = a.both80-a.staff80-a.occupancy+a.neither
    b = a.groupby(KEY+['floor'])[['interaction','joint']].mean().unstack('floor')
    b.columns=['_'.join(k) for k in b.columns]
    b['swing'] = b.interaction_delayed-b.interaction_none
    assert len(b)==36
    check=pd.read_csv(D/'information_prices/interaction.csv').set_index('floor')
    for floor in ['none','blind','delayed']:
        np.testing.assert_allclose([b['interaction_'+floor].mean(),b['joint_'+floor].mean()],
                                   check.loc[floor,['interaction','both80']].to_numpy(),atol=1e-11,rtol=0)
    # Compare signs in pairs; a change in the sign of an average is not a transition count.
    sign=lambda value:np.select([value>EPS,value< -EPS],['positive','negative'],'tie')
    b['from_sign']=sign(b.interaction_none)
    b['to_sign']=sign(b.interaction_delayed)
    counts=b.groupby(['from_sign','to_sign']).size().reset_index(name='settings')
    assert counts.settings.sum()==len(b)
    def summary(frame,axis,level):
        rows=[]
        for col in ['joint_delayed','joint_blind','interaction_none','interaction_delayed','interaction_blind','swing']:
            z=frame[col].to_numpy()
            rows.append(dict(omitted_axis=axis,omitted_level=level,measure=col,n=len(z),
                             mean=np.mean(z),median=np.median(z),positive=sum(z>EPS),negative=sum(z< -EPS)))
        return rows
    diagnostics=summary(b,'none',0)
    for key in KEY:
        for value in b.index.unique(key):
            diagnostics.extend(summary(b[b.index.get_level_values(key)!=value],key,value))
    return {'pairs':b.reset_index(),'directions':counts,'deletions':pd.DataFrame(diagnostics)}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    if not args.verify:OUT.mkdir(exist_ok=True,parents=True)
    results=compute()
    for name,table in results.items():
        dst=OUT/(name+'.csv')
        if args.verify:
            pd.testing.assert_frame_equal(pd.read_csv(dst),table,check_dtype=False,atol=1e-10,rtol=1e-9)
        else:
            table.to_csv(dst,index=False,float_format='%.13g')
    print(results['directions'].to_string(index=False))
    print(results['deletions'].query("omitted_axis=='none' or (omitted_axis=='deploy' and omitted_level==.28)").to_string(index=False))

