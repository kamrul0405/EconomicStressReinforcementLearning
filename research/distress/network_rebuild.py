"""Alternate full solver pass. Use serial HiGHS per process, no presolve.
See network_finalize.py for the two-pass consistency audit."""
import os,warnings
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
import network_approval as ap
import network_stress as st
import network_guard as gd
import network_trigger as tr
from network_budget import save,D,pd,np
from scipy.stats import qmc
from pathlib import Path
import time,argparse,json
fn=ap.milp
def direct(*a,**kw):
    kw['options'].update({'presolve':False,'threads':1,'parallel':False,'time_limit':15.})
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options.*')
        return fn(*a,**kw)
ap.milp=direct
def batch(args):
    i,u=args
    cache=D/'direct'/f'step{i}.json'
    if cache.exists():return json.loads(cache.read_text())
    x=runone(args)
    cache.write_text(json.dumps(x))
    return x
def runone(args):
    i,u=args
    a=st.one(i,u,False)
    if any(a[k+'_status']!='solution' for k,_,_ in st.ARMS):
        return a,None,None
    # Reconstruct both mandates from the saved precision of the inputs.
    r=pd.Series({k:float(f'{v:.12g}') if type(v) not in (str,int) else v for k,v in a.items()})
    b=tr.evaluate(r,False);c=gd.evaluate(r,False)
    return a,b,c
def run():
    u=qmc.Sobol(d=8,scramble=True,seed=5011).random_base2(10)
    a=[];b=[];c=[];start=time.monotonic()
    dest=D/'direct'
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as p:
        for row,s,t in p.map(batch,enumerate(u),chunksize=1):
            a.append(row)
            if s is not None:b.append(s);c.append(t)
            if len(a)%20==0:
                print(len(a),len(b),round(time.monotonic()-start,2),flush=True)
    for f,k in [(a,'uncertainty'),(b,'trigger'),(c,'guard')]:
        pd.DataFrame(f).to_csv(dest/(k+'.csv'),index=False,float_format='%.12g')
    z=st.classify(pd.read_csv(dest/'uncertainty.csv'))
    t=pd.read_csv(dest/'trigger.csv')
    h=pd.read_csv(dest/'guard.csv')
    print(st.summary(z).round(4).to_string(index=False))
    print('Direct pass saved. Use network_finalize.py --rebuilt to reconcile with the initial pass.')
    d=t.merge(h,on='sample',suffixes=('','_guard'))
    print('subset gap',max(d.rule_guard-d.rule_upper))
    assert (d.rule_guard<d.rule_upper+.001).all()
    print('max time gain',max(z.third_npv-z.central_upper),max(z.sixth_npv-z.third_upper))
    print('full pass ready')
if __name__=='__main__':run()