"""Prospective staffing-report experiment, see staff_value_protocol.md."""
import argparse,itertools
import numpy as np
import pandas as pd
from audit_information import D,setup,solve,bits,ok
from access_floor import C,N,propagate,accounting,EQUAL
from robustness25 import OLD,NEW,load_arm
OUT=D/'staff_value'
CAL=list(itertools.product([.055,.185],[.28,.42]))
TEST=list(itertools.product([.025,.085,.13,.28],[.23,.37,.49]))
QUOTES=[.045,.09,.135]
REL=[.6,.8,1.]
ARMS=[('neither',False,None),('occupancy',True,None)]+[
    (f'{a}{int(p*100)}',occ,p) for a,occ in [('staff',False),('both',True)] for p in REL]
def models():
    return {b:{(d,e):accounting(setup('US',d,e,b)) for d,e in CAL+TEST} for b in QUOTES}
# branch 0 is the seed-specific delayed PPO. Every branch commits just to
# a first action and an existing PPO continuation. Since all five initial
# actions are known valid and no future load enters, all branches are feasible.
def branches(seed,b):
    if seed=='DP':
        # Matched robust planning comparator. Average calibration rewards,
        # keep actual occupancy hidden until year two; no deployability/cost
        # observations after initial label. Same five-action menu.
        envs=[setup('US',dep,extra,b) for dep,extra in CAL]
        env=tuple(np.mean(v,axis=0) for v in zip(*envs))
        _,pol,_=solve(env,'reveal')
        late=np.array([[pol[t][c%3,15 if t==0 else bits[c//3]] for c in range(N)] for t in range(6)])
        pol=np.eye(5)[late]
        base=pol.copy()
        cont=[pol]
    else:
        base,early=[load_arm(a,seed) for a in ['late','B']]
        cont=[base,early]
    menu=[base]
    for continuation in cont:
        for action in range(5):
            p=continuation.copy()
            p[0]=np.eye(5)[action]
            # Only the initial state is reached at t=0. Enforce feasible
            # actions even in unreachable initial states for auditability.
            p[0,:,~ok[:,action],:]=np.eye(5)[0]
            menu.append(p)
    flow=np.stack([propagate(p) for p in menu])
    for x in flow:
        # Every available menu policy may be selected without either report.
        e,t=EQUAL['late']
        np.testing.assert_allclose(e@x,t,atol=1e-9,rtol=0.)
    return flow

def values(env,flows):
    v,limits,d=env
    cash=np.stack([np.bincount(C,weights=v*x,minlength=N) for x in flows])
    service=np.stack([limits['context']@x for x in flows])
    load=np.stack([d@x for x in flows])
    np.testing.assert_allclose(load,np.broadcast_to(load[:1],load.shape),atol=1e-9,rtol=0.)
    return cash,service,load[0]

def probs(dep,occ,rel):
    """Labels: B unknown=-1, staffing unknown=-1. P(label | hidden context)."""
    labels=list(itertools.product([0,1] if occ else [-1],[0,1] if rel else [-1]))
    p=[]
    for bl,sl in labels:
        a=np.ones(N)
        if occ:
            a*=((np.arange(N)//3)%2==bl)
        if rel:
            a*=rel if (dep>=.1)==sl else 1-rel
        p.append(a)
    np.testing.assert_allclose(np.sum(p,axis=0),1.,rtol=0.,atol=1e-12)
    return labels,np.array(p)

def select(cal,occ,rel,*,floor='delayed',blind_choice=None):
    # [case,branch,context], branch 0 fallback (not a privileged hidden input).
    cash,service=[np.array([x[i] for x in cal]) for i in [0,1]]
    # Strict comparator: start from the same flexible blind menu. Its
    # context-wise service becomes the new floor; the no-report policy
    # remains feasible as an option for either reported signal.
    default=np.zeros(N,dtype=int) if blind_choice is None else blind_choice[0,np.arange(N)%3]
    rows=np.arange(N)
    cash-=cash[:,default,rows][:,None,:]
    service-=service[:,default,rows][:,None,:]
    labels,prob=probs(CAL[0][0],occ,rel)
    probs_grid=np.array([probs(d,occ,rel)[1] for d,e in CAL])
    # [scenario,label,context]
    decisions=np.empty((len(labels),3),int)
    for z,label in enumerate(labels):
        for j in range(3):
            p=probs_grid[:,z,:]*(np.arange(N)[None,:]%3==j)
            mask=p>0
            safe=np.ones(cash.shape[1],dtype=bool) if floor=='none' else np.array([
                np.min(x[mask])>=-1e-9 for x in np.moveaxis(service,1,0)])
            expected=np.einsum('cmk,ck->m',cash,p)/p.sum()
            fallback=default[j]
            assert safe[fallback]
            expected[~safe]=-np.inf
            expected[fallback]=1e-9
            decisions[z,j]=expected.argmax()
    return decisions,labels

def measure(res,dep,occ,rel,choice,actual_rel,blind_choice=None):
    cash,service,load=res
    _,p=probs(dep,occ,actual_rel)
    contexts=np.arange(N)
    a=choice[:,contexts%3]  # no hidden input except generated report labels
    cash_i=cash[a,contexts]
    service_i=service[a,contexts]
    cash_out=np.sum(p*cash_i,axis=0)
    service_out=np.sum(p*service_i,axis=0)
    diff=(service_out-service[0])/load
    loss=(service_i-service[0][None,:])/load[None,:]
    feasible_label=loss[p>0]
    additional={}
    if blind_choice is not None:
        service_blind=service[blind_choice[0,contexts%3],contexts]
        blind_delta=(service_out-service_blind)/load
        blind_label_delta=(service_i-service_blind[None,:])/load[None,:]
        additional=dict(blind_context_losses=int((blind_delta < -1e-8).sum()),
                        blind_minimum_pp=100*blind_delta.min(),
                        blind_label_losses=int((blind_label_delta[p>0] < -1e-8).sum()))
    return dict(npv=cash_out.mean(),gain=cash_out.mean()-cash[0].mean(),
                service=service_out.sum()/load.sum(),context_losses=int((diff< -1e-8).sum()),
                minimum_pp=100*diff.min(),label_losses=int((feasible_label< -1e-8).sum()),
                min_label_pp=100*feasible_label.min(),**additional)

def run():
    model=models()
    rows=[];rules=[]
    for b in QUOTES:
        table=model[b]
        for seed in OLD+NEW+['DP']:
            flows=branches(seed,b)
            val={k:values(v,flows) for k,v in table.items()}
            cal=[val[key] for key in CAL]
            for arm,occ,rel in ARMS:
                choice,labels=select(cal,occ,rel)
                for i,(bl,sl) in enumerate(labels):
                    for j in range(3):
                        rules.append(dict(seed=str(seed),build=b,arm=arm,occupancy=bl,staff=sl,
                                          rho=j,branch=choice[i,j]))
                # Changed accuracy of the same 80%-reliable classifier, with
                # the screening rule frozen. Not required for no staff signal.
                reliabilities=[rel] if rel!=.8 else [rel,.6,1.]
                for actual in reliabilities:
                    for split,cases in [('cal',CAL),('test',TEST)]:
                        for dep,extra in cases:
                            m=measure(val[dep,extra],dep,occ,rel,choice,actual)
                            if split=='cal' and rel==actual:
                                assert m['label_losses']==0
                            rows.append(dict(seed=str(seed),sample=split,deploy=dep,extra=extra,
                                             build=b,arm=arm,accuracy=actual or 0.,**m))
    return pd.DataFrame(rows),pd.DataFrame(rules)
def ablate():
    model=models()
    rows=[];rules=[]
    arms=[('neither',False,None),('occupancy',True,None),('staff80',False,.8),('both80',True,.8)]
    for b in QUOTES:
        for seed in OLD+NEW+['DP']:
            flows=branches(seed,b)
            val={k:values(v,flows) for k,v in model[b].items()}
            cal=[val[k] for k in CAL]
            for floor in ('delayed','none','blind'):
                blind,_=select(cal,False,None,floor='none' if floor=='none' else 'delayed')
                for arm,occ,rel in arms:
                    choice,labels=select(cal,occ,rel,floor=floor,
                                         blind_choice=blind if floor=='blind' else None)
                    if arm=='neither':
                        np.testing.assert_array_equal(choice,blind)
                    for i,(bl,sl) in enumerate(labels):
                        for j in range(3):
                            rules.append(dict(seed=str(seed),build=b,arm=arm,floor=floor,
                                              occupancy=bl,staff=sl,rho=j,branch=choice[i,j]))
                    for split,cases in [('cal',CAL),('test',TEST)]:
                        for d,e in cases:
                            m=measure(val[d,e],d,occ,rel,choice,rel,blind)
                            if split=='cal' and floor=='blind':
                                assert m['blind_label_losses']==0
                            rows.append(dict(seed=str(seed),sample=split,deploy=d,extra=e,
                                             build=b,arm=arm,accuracy=rel or 0.,floor=floor,**m))
    r=pd.DataFrame(rows)
    return pd.concat([paired(part.copy()) for _,part in r.groupby('floor',sort=False)],
                     ignore_index=True),pd.DataFrame(rules)

def paired(rows):
    base=rows.query("arm=='neither'").set_index(['seed','sample','deploy','extra','build'])
    data=rows.join(base[['npv','service']],on=base.index.names,rsuffix='_blind')
    data['increment']=data.npv-data.npv_blind
    data['service_increment_pp']=100*(data.service-data.service_blind)
    return data
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    r,s=run()
    r=paired(r)
    t,u=ablate()
    for name,x in [('values',r),('rules',s),('ablation',t),('ablation_rules',u)]:
        f=OUT/(name+'.csv')
        if a.verify:
            pd.testing.assert_frame_equal(x,pd.read_csv(f,dtype={'seed':str}),
                                          check_dtype=False,atol=1e-9,rtol=1e-8)
        else:x.to_csv(f,index=False,float_format='%.13g')
    nom=r[(r.arm.isin(['neither','occupancy']))|(r.arm.str.endswith('80')&(r.accuracy==.8))]
    print(nom.assign(algorithm=np.where(nom.seed=='DP','DP','PPO')).groupby(
          ['algorithm','sample','arm'])[['increment','gain','service','context_losses','label_losses']].mean().to_string())
    print('Verified' if a.verify else 'Wrote',len(r),'evaluations')
if __name__=='__main__':main()

