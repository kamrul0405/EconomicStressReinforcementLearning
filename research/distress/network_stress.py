"""Joint cost and demand uncertainties. Reads no further issuer data."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from network_approval import solve
from network_budget import stream,D,save
import pandas as pd,numpy as np
from scipy.stats import qmc
import argparse, time
from pathlib import Path
ARMS=[('local',1,6),('central',4,6),('third',4,9),('sixth',4,12)]
def one(i,u,presolve=False):
    limit=106+8*u[0];delay=int(3+10*u[1]);p=.1+.25*u[2];common=u[3]
    rate=.08+.08*u[4];earn=1+2*u[5];conv=.45+.30*u[6];carry=.01+.03*u[7]
    a=np.array([[stream(t,k,months=144,equal_life=True,delay=delay,carry=carry,
               ebitda=earn,conversion=conv) for t in range(25)] for k in range(2)])
    curves=(a.cumsum(2),a@(1+rate)**(-np.arange(145)/12))
    row=dict(sample=i,line=4*limit,delay=delay,late=p,common=common,rate=rate,ebitda=earn,conversion=conv,carry=carry)
    for label,n,t in ARMS:
        try:r=solve(n,limit,t,1,1,delay,common,4,p,curves,timeout=4 if presolve else 30,presolve=presolve)
        except ValueError:
            row[label+'_status']='unresolved';continue
        if r is None:
            row[label+'_status']='infeasible';continue
        row[label+'_status']='solution'
        for key,val in zip(['launch','early','deferral','npv','upper','peak'],r[0]):row[label+'_'+key]=val
    if (row.get('third_npv',-np.inf)>row.get('central_upper',np.inf)+1e-5 or row.get('sixth_npv',-np.inf)>row.get('third_upper',np.inf)+1e-5) and presolve:
        return one(i,u,False)
    return row
def classify(z):
    z=z.copy()
    tags=[a[0]+'_status' for a in ARMS]
    z['funded']=(z[tags]=='solution').all(axis=1)
    z['unresolved']=(z[tags]=='unresolved').any(axis=1)
    z['positive']=z.funded&(z.local_npv>0)&(z.central_npv>0)
    z['material']=z.positive&(z.central_npv-z.local_upper>.1)
    z['premium']=z.central_npv-z.local_npv
    z['loss3']=z.central_npv-z.third_npv
    z['loss6']=z.central_npv-z.sixth_npv
    z['reversal3']=z.third_upper+.001<z.local_npv
    z['reversal6']=z.sixth_upper+.001<z.local_npv
    z['retained3']=z.third_npv>z.local_upper+.001
    z['retained6']=z.sixth_npv>z.local_upper+.001
    return z
def summary(z):
    z=classify(z)
    print(len(z),'unresolved',z.unresolved.sum(),'all funded',z.funded.sum())
    rows=[]
    for label,d in [('all_positive',z[z.positive]),('material',z[z.material]),('less_shared',z[z.material&(z.common<.5)]),('more_shared',z[z.material&(z.common>=.5)])]:
        rows.append([label,len(d),d.reversal3.sum(),d.retained3.sum(),d.reversal6.sum(),d.retained6.sum(),d.premium.median(),d.loss3.median(),d.loss6.median(),(d.premium-d.loss3).median()])
    return pd.DataFrame(rows,columns='set count reversed3 retained3 reversed6 retained6 median_premium median_cost3 median_cost6 median_net3'.split())
if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--verify',action='store_true');pa.add_argument('--full',action='store_true')
    args=pa.parse_args()
    u=qmc.Sobol(d=8,scramble=True,seed=5011).random_base2(10)
    if args.verify:
        z=pd.read_csv(D/'uncertainty.csv')
        assert len(z)==1024 and set(z['sample'])==set(range(len(z)))
        for i in (range(1024) if args.full else [0,1,2,3,257,533,821,1023]):
            r=one(i,u[i]);v=z.iloc[i]
            for a,_,_ in ARMS:
                if r[a+'_status']=='unresolved' or v[a+'_status']=='unresolved':continue
                assert r[a+'_status']==v[a+'_status']
                if r[a+'_status']=='solution':
                    assert v[a+'_npv']<=r[a+'_upper']+1e-5 and r[a+'_npv']<=v[a+'_upper']+1e-5
    else:
        import json,tempfile
        path=Path(tempfile.gettempdir())/'network_5011_research_clean.jsonl'
        rows=[];start=time.monotonic()
        if path.exists():rows=[json.loads(line) for line in path.read_text().splitlines()]
        for i in range(len(rows),len(u)):
            r=one(i,u[i]);rows.append(r)
            with path.open('a') as f:f.write(json.dumps(r)+'\n')
            if (i+1)%10==0:print(i+1,round(time.monotonic()-start,2),flush=True)
        for i,r in enumerate(rows):
            if r.get('third_npv',-np.inf)>r.get('central_upper',np.inf)+1e-5 or r.get('sixth_npv',-np.inf)>r.get('third_upper',np.inf)+1e-5:rows[i]=one(i,u[i],False)
        z=pd.DataFrame(rows)
        save(z,'uncertainty',False)
    report=summary(pd.read_csv(D/'uncertainty.csv'))
    save(report,'bands',args.verify);print(report.to_string(index=False))