"""Quantify whether the value of a central facility survives an approval lag.
An order can either be pre-authorised without the new report or scheduled
after the count of divisions late at month six becomes visible. No future
outcomes of follow-on orders can be observed. USD m. Integer recourse."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from network_replan import basis,milp,Bounds,LinearConstraint,comb
from network_budget import D,save
import pandas as pd,numpy as np
import argparse,itertools,time
def solve(n,limit,t,allow,aligned=1,delay=6,common=0,capex=4,p_late=.2,curves=None,timeout=15,trigger=False,presolve=False,guard=False):
    # x0: symmetric # per region at signing; next t-1 coordinates are
    # irrevocable forward orders. Remainder is a contingent schedule per state.
    cum,pv=basis(aligned,delay,capex) if curves is None else curves
    v=(1-p_late)*pv[0]+p_late*pv[1]
    prob=np.array([comb(n,k)*p_late**k*(1-p_late)**(n-k) for k in range(n+1)])*(1-common)
    prob[0]+=(1-p_late)*common;prob[n]+=p_late*common
    assert np.isclose(prob@np.arange(n+1),p_late*n)
    nx=t+(n+1)*(25-t)
    lower=np.zeros(nx);upper=np.full(nx,25*n)
    lower[0]=1;upper[0]=25
    if not allow:upper[1:t]=0
    obj=np.zeros(nx);obj[0]=n*v[0];obj[1:t]=v[1:t]
    m=[];lhs=[];rhs=[];cash=[];sched=[]
    for k,p in enumerate(prob):
        i=slice(t+k*(25-t),t+(k+1)*(25-t))
        obj[i]=v[t:]*p
        B=np.zeros((25,nx));B[0,0]=n;B[1:t,1:t]=np.eye(t-1);B[t:,i]=np.eye(25-t)
        G=cum.min(0).T@B
        G[:,0]=(n-k)*cum[0,0]+k*cum[1,0]
        H=G[:25+6+delay+12] # thereafter even the latest site has nonnegative monthly flows
        m.extend([H,B.sum(0)[None]]);lhs.extend([-n*limit]*len(H)+[n*25])
        rhs.extend([np.inf]*len(H)+[n*25])
        cash.append(G);sched.append(B)
    if trigger:
        assert n==4 and t==6
        for k,parent in [(1,0),(3,2),(4,2)]:
            # Schedules cannot use more than a single bit about the first wave.
            m.append(sched[k][t:]-sched[parent][t:])
            lhs.extend([0]*(25-t));rhs.extend([0]*(25-t))
    if guard:
        assert trigger
        for true,chosen in [(2,1),(1,2)]:
            # Enforce the opposite order on the two boundary states.
            extra=cum.min(0).T@sched[chosen]
            extra[:,0]=(n-true)*cum[0,0]+true*cum[1,0]
            m.append(extra);lhs.extend([-n*limit]*len(extra));rhs.extend([np.inf]*len(extra))
    result=milp(-obj,integrality=np.ones(nx),bounds=Bounds(lower,upper),
                  constraints=LinearConstraint(np.vstack(m),lhs,rhs),
                  options={'mip_rel_gap':1e-7,'time_limit':timeout,'presolve':presolve})
    if result.status==2:return None
    if result.x is None:raise ValueError((limit,t,allow,aligned,result.message))
    x=result.x.round()
    assert (x>=lower).all() and (x<=upper).all()
    expected=0.;peak=0.;records=[];h=0.
    for k,(p,G,B) in enumerate(zip(prob,cash,sched)):
        starts=(B@x).astype(int);assert starts.sum()==25*n
        values=x[0]*((n-k)*pv[0,0]+k*pv[1,0])+starts[1:]@v[1:]
        expected+=p*values
        h+=p*(starts@np.arange(25))
        # Rebuild each month's most adverse cash path independently.
        w=x[0]*((n-k)*cum[0,0]+k*cum[1,0])+starts[1:]@cum[:,1:].min(0)
        np.testing.assert_allclose(w,G@x,atol=1e-7)
        peak=max(peak,-w.min())
        records.append([k,p,values,-w.min(),';'.join(f'{j}:{a}' for j,a in enumerate(starts) if a)])
    assert peak<=n*limit+1e-6 and abs(expected+result.fun)<1e-6
    return [int(x[0]*4),int(x[1:t].sum()*4/n),h*4/n,expected*4/n,-result.mip_dual_bound*4/n,peak*4/n],records
def main(verify,full):
    rows=[];states=[]
    r=pd.read_csv(D/'replan.csv')
    scenarios=[(1,6,0,4),(0,6,0,4),(1,12,0,4),(1,6,.5,4),(1,6,1,4),(1,6,0,4.2)]
    for a,d,c,u in scenarios:
        for line in ([109,110,107,108,111,112,113] if (a,d,c,u)==scenarios[0] else [109,110]):
            for n in [1,4]:
                for month in ([6,9,12,7,8,10,15,18,24] if full else [6,9]):
                    for allow in [0,1]:
                        start=time.monotonic()
                        v=solve(n,line,month,allow,a,d,c,u)
                        if not v:continue
                        vals,rec=v
                        case=[a,d,c,u,line*4,n,month,allow]
                        rows.append(case+vals);states.extend([case+w for w in rec])
                        if c==0 and u==4 and not allow and (month==6 or month==9 and n==4):
                            name='late_report' if month==9 else ('pool' if n==4 else 'ring')
                            tag='base' if d==6 else 'delay12'
                            ref=r[(r.case==tag)&(r.aligned==a)&(r.cap==line*4)&(r.policy==name)].npv.item()
                            assert vals[3]-1e-5<=ref<=vals[4]+1e-5
                        print(case,round(vals[3],5),round(vals[4]-vals[3],5),round(time.monotonic()-start,2),flush=True)
    labels='aligned delay correlation capex line divisions review preauth'.split()
    z=pd.DataFrame(rows,columns=labels+'launch prefunded deferral npv upper peak'.split())
    y=pd.DataFrame(states,columns=labels+'late probability value peak schedule'.split())
    if verify:
        prior=pd.read_csv(D/'approval.csv')
        j=z.merge(prior,on=labels,suffixes=('_run','_old'),validate='1:1')
        assert len(j)==len(z)==len(prior)
        assert (j.npv_run<=j.upper_old+1e-5).all() and (j.npv_old<=j.upper_run+1e-5).all()
    else:
        save(z,'approval',False);save(y,'approval_states',False)
    print('bounds',len(z),(z.upper-z.npv).max())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--full',action='store_true')
    args=p.parse_args();main(args.verify,args.full)