"""Choose reports at a common fee per site. All profiles arrive by year two."""
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations
import argparse
OUT=Path('results/advance')
def run(verify):
    a=pd.read_csv('results/audit_value/timing.csv')
    a=a[a.feedback=='reveal']
    rows=[]
    for key,d in a.groupby(['market','deploy','extra','build']):
        assert set(d.rho)=={0,.5,.9}
        neither,A,B,both=d[['history','A','B','full']].mean()
        price=np.array([0,1,1,2])
        val=np.array([neither,A,B,both])
        fast=max(A,B)
        lower=both-fast
        upper=fast-neither
        gap=both-neither
        eps=1e-9
        valid=upper>lower+eps
        name='tie' if abs(A-B)<=eps else 'A' if A>B else 'B'
        # Verify the upper envelope by evaluating the interior of every fee interval.
        breaks={0.,1.}
        for i,j in combinations(range(4),2):
            if price[i]!=price[j]:
                fee=(val[j]-val[i])/(price[j]-price[i])
                if fee>0.:breaks.add(fee)
        checks=sorted(breaks)
        for l,h in zip(checks,checks[1:]):
            f=(l+h)/2
            gains=val-price*f
            if valid:
                target=3 if f<lower else (1 if A>B else 2) if f<upper else 0
            else:target=3 if f<gap/2 else 0
            assert abs(gains[target]-max(gains))<eps
        rows.append([*key,neither,A,B,both,name,lower,upper,valid,upper-lower])
    r=pd.DataFrame(rows,columns='market deploy extra build neither A B both best_single lower upper single_interval width'.split())
    assert len(r)==54
    if verify:pd.testing.assert_frame_equal(pd.read_csv(OUT/'fees.csv'),r,atol=1e-10,rtol=1e-9)
    else:r.to_csv(OUT/'fees.csv',index=False,float_format='%.13g')
    print(r[r.single_interval].groupby(['market','best_single']).size())
    print(r.query('deploy==.1 & extra==.34 & build==.08').to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    run(p.parse_args().verify)
