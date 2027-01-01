"""Independent paired seed reproduction; matched policy-menu falsification."""
import argparse,time,json
from pathlib import Path
import numpy as np
from audit_information import D,ok
from audit_ppo import mapping
from advance_report import map_first
from access_floor import propagate, accounting, setup, stress, EQUAL, C,N,metrics
import pandas as pd
OLD=[21,42,63,84,105]
NEW=[126,147,168,189,210]
OUT=D/'robustness25'

def fit():
    import closure_ppo_gpu as algo
    dev=algo.Device()
    print(dev.dev.name,'active transitions per fit',algo.nactive*algo.UPDATES,flush=True)
    start=time.monotonic()
    for seed in NEW:
        for arm in ['late','B']:
            path=OUT/f'{arm}_{seed}.npz'
            if path.exists():
                print('Skip existing',path,flush=True)
                continue
            z,v,p,h=algo.train(seed,False,dev,mapping('late') if arm=='late' else map_first('B'))
            np.savez_compressed(path,logits=z,critic=v,policy=p,history=h)
            print(arm,seed,h[-1],flush=True)
    meta=dict(device=dev.dev.name,transitions_per_fit=algo.nactive*algo.UPDATES,
              gpu_kernel_seconds=dev.sec,wall_seconds=time.monotonic()-start,seeds=NEW)
    (OUT/'training.json').write_text(json.dumps(meta,indent=2))

def load_arm(arm,seed):
    idx=mapping('late') if arm=='late' else map_first('B')
    if seed in OLD:
        path=(D/'audit_value'/f'late_{seed}.npz' if arm=='late' else
              D/'advance'/f'early_B_{seed}.npz')
    else:
        path=OUT/f'{arm}_{seed}.npz'
    with np.load(path) as z:
        pol=z['policy']
        np.testing.assert_array_equal(pol.ravel(),pol.ravel()[idx])
        valid_logits=np.where(ok[(idx//3)%6],z['logits'][idx],-np.inf)
        np.testing.assert_array_equal(valid_logits.argmax(1),pol.ravel())
        assert (z['history'][-1,:2]==[274,7854210]).all()
        # Exact replay of training's final unregularised financial objective.
        v,*_=accounting(setup('US',.1,.34,.08))
        np.testing.assert_allclose(v@propagate(np.eye(5)[pol])/N,z['history'][-1,2],atol=1e-9,rtol=0.)
        return np.eye(5)[pol]

def assemble(policy):
    # Each branch has a constant first choice conditional on observable rho.
    late,early=policy
    branch=[late]
    for guess in [0,1]:
        p=early.copy()
        p[0]=early[0,3*guess+np.arange(N)%3]
        branch.append(p)
    return branch,np.stack([propagate(p) for p in branch])

def choose(branch,flows,calibration,observes,allow_wrong=True):
    """Maximise mean NPV conditional on each observable report; no hidden inputs."""
    value,limits,demand=calibration
    ncash=np.stack([np.bincount(C,weights=value*x) for x in flows])
    service=np.stack([limits['context']@x for x in flows])
    relative_cash=ncash-ncash[:1]
    relative_service=service-service[:1]
    base=flows[0]
    signal=np.arange(N)%3
    if observes:
        signal+=3*((np.arange(N)//3)%2)
    choice=np.empty(N,dtype=int)
    for s in np.unique(signal):
        contexts=np.flatnonzero(signal==s)
        options=(0,1,2) if allow_wrong or not observes else (0,1+s//3)
        safe=[u for u in options if relative_service[u,contexts].min()>=-1e-9]
        assert 0 in safe
        # Select delayed on exact ties. Require >1e-9 to displace it.
        q=max(safe,key=lambda u:relative_cash[u,contexts].mean() if u else 1e-9)
        choice[contexts]=q
    pol=np.stack(branch,axis=0)[choice[None,:],np.arange(6)[:,None],np.arange(N)[None,:]]
    x=propagate(pol)
    np.testing.assert_allclose(x,flows[choice[C],np.arange(C.size)],rtol=0,atol=1e-9)
    e,b=EQUAL['B' if observes else 'late']
    np.testing.assert_allclose(e@x,b,rtol=0,atol=1e-9)
    assert (limits['context']@(x-base)).min()>=-1e-8
    assert value@(x-base)>=-1e-8
    return x,choice

def evaluate():
    nominal=accounting(setup('US',.1,.34,.08))
    cases=[(.1,.34,.08,*nominal),*stress()]
    calibration={cost:accounting(setup('US',.1,.34,cost)) for cost in {z[2] for z in cases}}
    rows=[];decisions=[]
    for seed in OLD+NEW:
        late,early=[load_arm(a,seed) for a in ['late','B']]
        branch,branches=assemble((late,early))
        base=branches[0]
        raw=propagate(early)
        for cost,calib in sorted(calibration.items()):
            menu={}
            for observes,allow_wrong,name in [(True,True,'true_menu'),(False,True,'blind_menu'),(True,False,'matched_only')]:
                menu[name]=choose(branch,branches,calib,observes,allow_wrong)
                for k,u in enumerate(menu[name][1]):
                    decisions.append(dict(seed=seed,build=cost,policy=name,context=k,branch=u))
            assert calib[0]@(menu['true_menu'][0]-menu['blind_menu'][0])>=-1e-8
            for dep,extra,build,v,L,d in cases:
                if build!=cost:
                    continue
                for name,flow in [('raw',raw),('late',base),*((key,x[0]) for key,x in menu.items())]:
                    m=metrics(v,L,d,flow,base)
                    rows.append(dict(seed=seed,cohort='new' if seed in NEW else 'original',
                                     deploy=dep,extra=extra,build=build,policy=name,
                                     gain=m['npv']-v@base/N,**m))
    return pd.DataFrame(rows),pd.DataFrame(decisions)

def summarise(q):
    b=q.query("deploy==.1 and extra==.34 and build==.08")
    print('Base case',b.groupby(['cohort','policy'])[['gain','npv','service','worst_pp','cases_down']].mean().to_string())
    a=q.drop(index=b.index)
    for cohort,z in a.groupby('cohort'):
        print(cohort)
        print(z.groupby('policy').agg(mean=('gain','mean'),worst=('gain','min'),
                                    violations=('cases_down',lambda x:sum(x>0))).to_string())
        gap=z.pivot(index=['seed','deploy','extra','build'],columns='policy',values='gain')
        shifts=gap.groupby(['deploy','extra','build']).mean()
        print('True - blind mean', (gap.true_menu-gap.blind_menu).mean())
        print('True > blind settings',sum(shifts.true_menu>shifts.blind_menu+1e-9),
              'True < blind',sum(shifts.true_menu<shifts.blind_menu-1e-9))
        print('Mean true > delayed',sum(shifts.true_menu>1e-9),
              'mean blind > delayed',sum(shifts.blind_menu>1e-9))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',action='store_true')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.train:fit()
    q,d=evaluate()
    for name,x in [('replay',q),('decisions',d)]:
        path=OUT/(name+'.csv')
        if a.verify:
            pd.testing.assert_frame_equal(x,pd.read_csv(path),check_dtype=False,rtol=1e-8,atol=1e-9)
        else:
            x.to_csv(path,index=False,float_format='%.13g')
    summarise(q)
    print('Verified' if a.verify else 'Wrote',len(q),'evaluations')

if __name__=='__main__':main()

