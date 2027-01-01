"""Perfect-foresight cost floor; not a feasible policy and not training labels."""
import argparse
from scipy.optimize import Bounds,LinearConstraint,milp
from scarcity_env import *

SERVICES=['MRI','CT','NON_OBSTETRIC_ULTRASOUND','ECHOCARDIOGRAPHY','COLONOSCOPY','GASTROSCOPY']

def best(w,d,cap):
    # Eventual purchases can be advanced to t=0 at identical price, weakly
    # reducing the need for other supply. Variables: buy n; rent 6n; overflow 6.
    n=len(w); m=n*7
    benefit=w[:,None]*d.clip(max=1)
    gross=(d*w[:,None]).sum(0)
    obj=np.r_[2.4*w-benefit.sum(1),(.6*w[:,None]-benefit).ravel(),np.ones(6)]
    matrix=np.zeros((6*n+6,m+6))
    i=np.arange(6*n)
    matrix[i,i//6]=1
    matrix[i,i+n]=1
    matrix[-6:,:n]=-benefit.T
    matrix[i%6+6*n,i+n]=-benefit.ravel()
    matrix[-6:,-6:]=-np.eye(6)
    limit=np.r_[np.ones(6*n),cap*w.sum()-gross]
    result=milp(obj,integrality=np.r_[np.ones(m),np.zeros(6)],
                bounds=Bounds(0,np.r_[np.ones(m),np.full(6,np.inf)]),
                constraints=LinearConstraint(matrix,-np.inf,limit),
                options={'mip_rel_gap':0.0})
    assert result.success
    buy=result.x[:n].round()
    rent=result.x[n:m].reshape(n,6).round()
    assert np.all(buy[:,None]+rent<=1)
    spot=(np.maximum(0,d-buy[:,None]-rent)*w[:,None]).sum(0)
    ledger=w@(2.4*buy+.6*rent.sum(1))+spot.sum()+np.maximum(0,spot-cap*w.sum()).sum()
    np.testing.assert_allclose(ledger,result.fun+gross.sum(),atol=1e-5)
    return ledger

def main(verify):
    rows=[]
    for test in SERVICES:
        e=cohort(test)
        for cap in CAP:
            floor=0
            bought=cost(e,np.full_like(e['d'],2,int),cap)[0]
            for j in range(len(e['tot'])):
                z=e['id']==j
                optimal=best(e['w'][z],e['d'][z],cap)
                assert optimal<=bought[j]+1e-6
                floor+=optimal
            rows.append([test,cap,len(e['tot']),bought.sum(),floor])
        print(test,flush=True)
    df=pd.DataFrame(rows,columns='test cap groups purchase oracle'.split())
    file=O/'perfect.csv'
    if verify:pd.testing.assert_frame_equal(df,pd.read_csv(file),atol=1e-6,rtol=1e-8)
    else: df.to_csv(file,index=False,float_format='%.12g')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
