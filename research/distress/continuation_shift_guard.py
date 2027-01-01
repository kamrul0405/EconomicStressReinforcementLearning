"""Broaden the service-only support for the same continuation menu.
See continuation_shift_guard_protocol.md. Finance valuation remains unchanged."""
import argparse
import numpy as np
import pandas as pd
from continuation_shift import OUT, ARMS, OLD, branches
from audit_information import setup
from access_floor import accounting,N
from staff_value import models, CAL, TEST, QUOTES, values, measure, probs
from robustness25 import load_arm

GRID=np.linspace(0,.35,98)
MID=(GRID[1:]+GRID[:-1])/2
assert not np.isclose(GRID[:,None],np.unique([x[0] for x in TEST])).any()

def support(flows,grid):
    svc=[accounting(setup('US',d,.35,.09))[1]['context'] for d in grid]
    arr=np.stack([x@flows.T for x in svc]).transpose(0,2,1)
    return arr-arr[:,:1,:]

def choose(cal,occ,rel,delta):
    # Labels only influence which states are compatible, and their relative
    # likelihood in the original financial calibration.
    cash=np.stack([x[0] for x in cal]);cash=cash-cash[:,:1]
    labels,_=probs(CAL[0][0],occ,rel)
    pcal=np.stack([probs(d,occ,rel)[1] for d,e in CAL]);ptest=np.stack([probs(d,occ,rel)[1] for d in GRID]);pmid=np.stack([probs(d,occ,rel)[1] for d in MID]);cx=np.arange(N)%3
    decisions=np.zeros((len(labels),3),int)
    for label in range(len(labels)):
        for j in range(3):
            support_mask=(ptest[:,label,:]>0)&(cx[None,:]==j)
            permitted=(np.min(delta.transpose(1,0,2)[:,support_mask],axis=1)>=-1e-9)
            assert permitted[0]
            pr=pcal[:,label,:]*(cx[None,:]==j)
            score=np.einsum('cmk,ck->m',cash,pr)/pr.sum();score[~permitted]=-np.inf;score[0]=1e-9
            decisions[label,j]=score.argmax()
    return decisions,labels,pmid

def run():
    cases=models(); rows=[];check=[];rules=[]
    for seed in OLD:
        base=load_arm('late',seed);flows=branches(seed,'shifted',base)
        delta=support(flows,GRID);mid=support(flows,MID)
        # Original valuation, new service screening.
        for b in QUOTES:
            val={k:values(v,flows) for k,v in cases[b].items()};cal=[val[k] for k in CAL]
            blind,_,_=choose(cal,False,None,delta)
            for arm,occ,rel in ARMS:
                decision,labels,pmid=choose(cal,occ,rel,delta)
                if arm=='neither':np.testing.assert_array_equal(decision,blind)
                ix=np.arange(N)%3
                chosen=mid[:,decision[:,ix],np.arange(N)]
                minimum=chosen[pmid>0].min()
                check.append([seed,b,arm,minimum,int((chosen[pmid>0] < -1e-8).sum())])
                for lab,(o,s) in enumerate(labels):
                    for j in range(3):rules.append([seed,b,arm,o,s,j,decision[lab,j]])
                for split,grid in [('cal',CAL),('test',TEST)]:
                    for d,e in grid:
                        m=measure(val[d,e],d,occ,rel,decision,rel,blind)
                        if split=='cal':assert m['label_losses']==0
                        rows.append(dict(seed=seed,build=b,arm=arm,sample=split,deploy=d,extra=e,**m))
    r=pd.DataFrame(rows);idx=['seed','build','sample','deploy','extra'];q=r[r.arm=='neither'].set_index(idx)
    r=r.join(q[['npv','service']],on=idx,rsuffix='_blind');r['increment']=r.npv-r.npv_blind;r['service_increment_pp']=100*(r.service-r.service_blind)
    p=r.pivot(index=idx,columns='arm',values='npv').rename_axis(None,axis=1).reset_index();p['interaction']=p.both80-p.occupancy-p.staff80+p.neither
    summary=r.groupby(['sample','arm']).agg(npv=('npv','mean'),increment=('increment','mean'),gain=('gain','mean'),pooled_service=('service','mean'),violations=('context_losses',lambda x:int((x>0).sum())),label_violations=('label_losses',lambda x:int((x>0).sum())),blind_violations=('blind_context_losses',lambda x:int((x>0).sum()))).reset_index()
    return {'guard_values':r,'guard_interaction':p,'guard_summary':summary,'guard_rules':pd.DataFrame(rules,columns='seed build arm occupancy staff rho branch'.split()),'guard_midpoints':pd.DataFrame(check,columns='seed build arm minimum_discounted_service_delta losses'.split())}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');a=parser.parse_args();res=run()
    for k,d in res.items():
        f=OUT/(k+'.csv')
        if a.verify:pd.testing.assert_frame_equal(pd.read_csv(f),d,check_dtype=False,atol=1e-9,rtol=1e-8)
        else:d.to_csv(f,index=False,float_format='%.13g')
    print(res['guard_summary'].to_string(index=False));print(res['guard_interaction'].groupby('sample').interaction.mean());print(res['guard_midpoints'].groupby('arm')[['minimum_discounted_service_delta','losses']].agg(['min','sum']))
    print('Verified' if a.verify else 'Wrote',len(res),'tables')
if __name__=='__main__':main()

